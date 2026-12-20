//! Batched (B=4) streaming synthesis orchestration, segment planning, and pull-mode channel stream.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{mpsc, Arc};

use voice_contract::{CancelToken, ThermalLevel, TtsError, AUDIO_BYTES_PER_SAMPLE};
use voice_hal::dsp::{
    f32_to_pcm16_le_with_gain_limit, SonicStreamScaler, StreamingSilenceTrimmer,
};
use voice_hal::{ClusterRole, ClusterThreadPool};

use super::anchor::VoiceAnchorMode;
use super::custom_voices::resolve_custom_voice_prompt;
use super::resident::ensure_prompt_embeds_cached;
use super::super::{
    scheduler, BatchPatchEvent, StreamingResampler, VoxCpmGenerateConfig, VoxCpmVoicePrompt,
    VOCODER_JOB_QUEUE_CAPACITY,
};
use super::super::audio_vae::AudioVaeStage;
use super::{snapshot_voice_prompt, VoxCpm15Pipeline};
use voice_runtime::accel::PerfHint;
use voice_runtime::decoder::DecoderSession;
use voice_runtime::diagnostics;
use voice_runtime::profile::Stage;
use voice_runtime::stream::WorkerPermit;
use voice_runtime::thermal;
use crate::voice_store::is_valid_custom_voice_id;
use crate::BatchSynthesisPipeline;

impl VoxCpm15Pipeline {
    pub(super) fn synthesize_batch_stream_impl(
        &self,
        sentences: Vec<String>,
        voice_id: String,
        speech_rate: f32,
        control_prompt: Option<String>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn crate::BatchPcmStream>, TtsError> {
        let output_hz = self.output_hz;
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if !self.supports_batch4() {
            return Err(TtsError::InvalidArgument(
                "B=4 not active on current VoxCPM2 profile".into(),
            ));
        }
        if !speech_rate.is_finite() {
            return Err(TtsError::InvalidArgument(
                "speech_rate must be finite".into(),
            ));
        }
        let speech_rate = speech_rate.clamp(0.5, 2.5);
        let style_control = control_prompt
            .as_deref()
            .and_then(crate::style::sanitize_control_prompt);
        let is_custom_voice = is_valid_custom_voice_id(&voice_id);
        let builtin_voice_info = if !is_custom_voice {
            self.voices.iter().find(|voice| voice.voice_id == voice_id).cloned()
        } else {
            None
        };
        let (prompt_key, initial_prompt) = match snapshot_voice_prompt(
            &self.voices,
            &self.custom_voices,
            &self.shared,
            &voice_id,
            VoiceAnchorMode::LockedVoice,
            None,
        ) {
            Ok(pair) => pair,
            Err(TtsError::UnknownVoice(_))
                if is_custom_voice
                    && self
                        .custom_digests
                        .read()
                        .unwrap_or_else(|e| e.into_inner())
                        .contains_key(&voice_id) =>
            {
                (voice_id.clone(), None)
            }
            Err(e) => return Err(e),
        };
        let _ = self.current_prepared()?;
        let prepared = Arc::clone(&self.prepared);
        let cache_dir = self.cache_dir.clone();
        let shared = Arc::clone(&self.shared);
        let voices_dir = Arc::clone(&self.voices_dir);
        let custom_digests = Arc::clone(&self.custom_digests);
        let builtin_anchor_lock = Arc::clone(&self.builtin_anchor_lock);
        let encode_gate = Arc::clone(&self.encode_gate);
        let has_audio_encoder = self.has_audio_encoder;
        let profile = self.profile.clone();
        let decoder_factory = self.decoder_factory.clone();
        let htp_perf_hint = self.htp_perf_hint;
        let status = self
            .thermal_status
            .clone()
            .unwrap_or_else(|| Arc::new(AtomicU8::new(thermal as u8)));
        let permit = WorkerPermit::acquire_with_cap(&status, 1)?;
        let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(16);
        let cancel_worker = cancel.clone();

        // First pull publishes AUTO feedback before the worker chooses a width.
        // Fixed-width callers read without reporting and retain the old policy.
        let (start_tx, start_rx) = mpsc::channel();
        let runway = Arc::new(scheduler::PlaybackRunway::default());
        let worker_runway = Arc::clone(&runway);
        let worker = std::thread::Builder::new()
            .name("voxcpm15-batch4".into())
            .spawn(move || {
                let _permit = permit;
                if !wait_for_batch_start(&start_rx, &cancel_worker) {
                    return;
                }
                if cancel_worker.is_cancelled() {
                    let _ = send_batch_cancellable(
                        &tx,
                        BatchStreamItem::Error(TtsError::Cancelled),
                        &cancel_worker,
                    );
                    return;
                }
                if sentences.is_empty() {
                    let _ = send_batch_cancellable(&tx, BatchStreamItem::Done, &cancel_worker);
                    return;
                }

                // Preprocess & bound every input item through the shared text frontend so:
                // 1) empty/punctuation-only items emit 0 patches (never gibberish);
                // 2) oversized items are split into KV-safe segments mapped back to their caller index.
                let batch_plan = plan_batch_segments(&sentences);
                if batch_plan.segments.is_empty() {
                    for sentence_idx in 0..sentences.len() {
                        if !send_batch_cancellable(
                            &tx,
                            BatchStreamItem::Pcm {
                                sentence_idx: sentence_idx as u32,
                                bytes: Vec::new(),
                                sentence_done: true,
                            },
                            &cancel_worker,
                        ) {
                            return;
                        }
                    }
                    let _ = send_batch_cancellable(&tx, BatchStreamItem::Done, &cancel_worker);
                    return;
                }

                let resident = match prepared.read().unwrap_or_else(|e| e.into_inner()).as_ref() {
                    Some(r) => Arc::clone(r),
                    None => {
                        let _ = send_batch_cancellable(
                            &tx,
                            BatchStreamItem::Error(Self::parked_error()),
                            &cancel_worker,
                        );
                        return;
                    }
                };
                let container = &resident.borrow_owner().0;
                let eng = resident.borrow_dependent();
                let level = || ThermalLevel::from(status.load(Ordering::Acquire));

                let ar_threads =
                    thermal::select_ar_threads_for_batch(&profile, level(), 4);
                let ar_pool =
                    ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(ar_threads));
                let _ = ar_pool.pin_caller_slot();

                let voc_cores = super::select_htp_vocoder_cores(
                    &profile,
                    ar_pool.core_ids().len(),
                    level(),
                );
                let voc_pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, voc_cores);

                let lock_perf_hint = if level() < ThermalLevel::Moderate {
                    htp_perf_hint
                } else {
                    PerfHint::from_thermal(level())
                };
                let mut active_prompt_snap = initial_prompt;
                if active_prompt_snap.is_none() && !is_custom_voice {
                    active_prompt_snap = shared.get_prompt_snapshot(&prompt_key);
                }
                let active_prompt: Option<VoxCpmVoicePrompt> = match active_prompt_snap {
                    Some((prompt_version, mut pr)) => {
                        if let Err(e) = ensure_prompt_embeds_cached(
                            &prompt_key,
                            prompt_version,
                            &mut pr,
                            eng,
                            &ar_pool,
                            &shared,
                            lock_perf_hint,
                            &cancel_worker,
                        ) {
                            let _ = send_batch_cancellable(
                                &tx,
                                BatchStreamItem::Error(e),
                                &cancel_worker,
                            );
                            return;
                        }
                        Some(pr)
                    }
                    None if is_custom_voice => {
                        match resolve_custom_voice_prompt(
                            &voice_id,
                            &cache_dir,
                            container,
                            has_audio_encoder,
                            eng,
                            &ar_pool,
                            &shared,
                            &voices_dir,
                            &custom_digests,
                            &encode_gate,
                            lock_perf_hint,
                            &cancel_worker,
                        ) {
                            Ok((_, pr)) => Some(pr),
                            Err(e) => {
                                let _ = send_batch_cancellable(
                                    &tx,
                                    BatchStreamItem::Error(e),
                                    &cancel_worker,
                                );
                                return;
                            }
                        }
                    }
                    None if !is_custom_voice => {
                        let Some(ref b_voice) = builtin_voice_info else {
                            let _ = send_batch_cancellable(
                                &tx,
                                BatchStreamItem::Error(TtsError::UnknownVoice(voice_id)),
                                &cancel_worker,
                            );
                            return;
                        };
                        match VoxCpm15Pipeline::ensure_builtin_prompt_locked(
                            b_voice,
                            container,
                            &cache_dir,
                            has_audio_encoder,
                            eng,
                            &ar_pool,
                            &shared,
                            &voices_dir,
                            &builtin_anchor_lock,
                            &encode_gate,
                            lock_perf_hint,
                            Some(&status),
                            &cancel_worker,
                        ) {
                            Ok((_, pr)) => Some(pr),
                            Err(e) => {
                                let _ = send_batch_cancellable(
                                    &tx,
                                    BatchStreamItem::Error(e),
                                    &cancel_worker,
                                );
                                return;
                            }
                        }
                    }
                    None => None,
                };

                let perf_hint = if level() < ThermalLevel::Moderate {
                    htp_perf_hint
                } else {
                    PerfHint::from_thermal(level())
                };
                let cfg = VoxCpmGenerateConfig {
                    retry_badcase: false,
                    seed: 42,
                    prompt: active_prompt,
                    perf_hint,
                    style_control,
                    ..Default::default()
                };

                let (patch_tx, patch_rx) =
                    mpsc::sync_channel::<BatchPatchEvent>(VOCODER_JOB_QUEUE_CAPACITY * 4);
                let p_frames = eng.dims.patch_size;
                let native_sr = eng.dims.sample_rate;
                let failed = Arc::new(AtomicBool::new(false));
                let failed_voc = Arc::clone(&failed);

                let res = std::thread::scope(|s| {
                    let tx_voc = tx.clone();
                    let cancel_voc = cancel_worker.clone();
                    let audio_vae = &eng.audio_vae;
                    let factory = decoder_factory.as_ref();

                    let voc_handle = s.spawn(move || -> Result<(), TtsError> {
                        let _ = voc_pool.pin_caller_slot();
                        let mut decoder = DecoderSession::new(
                            factory,
                            || Box::new(AudioVaeStage::new(audio_vae)),
                            audio_vae.hop_length,
                            Stage::AudioVae,
                        )?;
                        let mut resampler =
                            StreamingResampler::new(native_sr, output_hz);
                        let mut trimmer = StreamingSilenceTrimmer::new(output_hz as usize);
                        let mut scaler = SonicStreamScaler::new(output_hz as usize);
                        let use_rate = (speech_rate - 1.0).abs() >= 1e-3;
                        let mut batch_buf: Vec<f32> = Vec::new();
                        let mut emitted_any = false;

                        let emit_bytes = |sentence_idx: usize,
                                          samples: &[f32],
                                          sentence_done: bool|
                         -> bool {
                            if samples.is_empty() && !sentence_done {
                                return true;
                            }
                            let mut bytes =
                                vec![0u8; samples.len() * AUDIO_BYTES_PER_SAMPLE];
                            if !samples.is_empty() {
                                let n = f32_to_pcm16_le_with_gain_limit(samples, 0.0, &mut bytes);
                                bytes.truncate(n);
                            }
                            send_batch_cancellable(
                                &tx_voc,
                                BatchStreamItem::Pcm {
                                    sentence_idx: sentence_idx as u32,
                                    bytes,
                                    sentence_done,
                                },
                                &cancel_voc,
                            )
                        };

                        let flush_segment = |sentence_idx: usize,
                                             sentence_done: bool,
                                             decoder: &mut DecoderSession<'_, [f32]>,
                                             resampler: &mut StreamingResampler,
                                             trimmer: &mut StreamingSilenceTrimmer,
                                             scaler: &mut SonicStreamScaler|
                         -> Result<(), TtsError> {
                            let tail = resampler.convert(&[], true);
                            let mut trimmed_tail = trimmer.push(&tail);
                            trimmed_tail.extend_from_slice(&trimmer.flush());
                            let out_tail = if use_rate {
                                let mut s = scaler.push(&trimmed_tail, speech_rate);
                                s.extend_from_slice(&scaler.flush(speech_rate));
                                s
                            } else {
                                trimmed_tail
                            };
                            if !emit_bytes(sentence_idx, &out_tail, sentence_done) {
                                return Err(TtsError::Cancelled);
                            }
                            if sentence_done {
                                diagnostics::log(|| format!("decoder finished owner={sentence_idx}"));
                            }
                            decoder.reset();
                            resampler.reset();
                            trimmer.reset();
                            scaler.reset();
                            Ok(())
                        };

                        // Clean 1-slot peek loop guarantees decoder/resampler/trimmer/scaler are
                        // ALWAYS reset across every segment/sentence boundary.
                        let mut peeked: Option<BatchPatchEvent> = None;
                        loop {
                            let ev = match peeked.take() {
                                Some(ev) => ev,
                                None => match patch_rx.recv() {
                                    Ok(ev) => ev,
                                    Err(_) => break,
                                },
                            };
                            if cancel_voc.is_cancelled() || failed_voc.load(Ordering::Acquire) {
                                return Err(TtsError::Cancelled);
                            }
                            match ev {
                                BatchPatchEvent::SegmentBreak { sentence_idx } => {
                                    flush_segment(
                                        sentence_idx,
                                        false,
                                        &mut decoder,
                                        &mut resampler,
                                        &mut trimmer,
                                        &mut scaler,
                                    )?;
                                }
                                BatchPatchEvent::SentenceEnd { sentence_idx } => {
                                    flush_segment(
                                        sentence_idx,
                                        true,
                                        &mut decoder,
                                        &mut resampler,
                                        &mut trimmer,
                                        &mut scaler,
                                    )?;
                                }
                                BatchPatchEvent::Patch {
                                    sentence_idx,
                                    patch,
                                } => {
                                    batch_buf.clear();
                                    batch_buf.extend_from_slice(&patch);
                                    let mut batched_patches = 1usize;

                                    if emitted_any {
                                        while batched_patches < 4 {
                                            match patch_rx.try_recv() {
                                                Ok(BatchPatchEvent::Patch {
                                                    sentence_idx: next_idx,
                                                    patch: next_p,
                                                }) if next_idx == sentence_idx => {
                                                    batch_buf.extend_from_slice(&next_p);
                                                    batched_patches += 1;
                                                }
                                                Ok(other) => {
                                                    peeked = Some(other);
                                                    break;
                                                }
                                                Err(_) => break,
                                            }
                                        }
                                    }

                                    let pcm_native = decoder.decode(
                                        &batch_buf,
                                        batched_patches * p_frames,
                                        &voc_pool,
                                        &cancel_voc,
                                    )?;
                                    let pcm = resampler.convert(&pcm_native, false);
                                    let trimmed = trimmer.push(&pcm);
                                    let scaled = if use_rate {
                                        scaler.push(&trimmed, speech_rate)
                                    } else {
                                        trimmed
                                    };
                                    if !emit_bytes(sentence_idx, &scaled, false) {
                                        return Err(TtsError::Cancelled);
                                    }
                                    emitted_any = true;
                                }
                            }
                        }
                        Ok(())
                    });

                    let seg_texts: Vec<String> =
                        batch_plan.segments.iter().map(|seg| seg.text.clone()).collect();
                    let mut next_owner_to_emit = 0usize;
                    let total_owners = sentences.len();

                    let ar_res = eng
                        .generate_latents_sentences_batch_with_thermal(
                            &ar_pool,
                            &seg_texts,
                            4,
                            &cfg,
                            &cancel_worker,
                            Some(&status),
                            Some(&worker_runway),
                            |ev| match ev {
                                BatchPatchEvent::Patch {
                                    sentence_idx: seg_idx,
                                    patch,
                                } => {
                                    let owner = batch_plan.segments[seg_idx].owner_idx;
                                    while next_owner_to_emit < owner {
                                        patch_tx
                                            .send(BatchPatchEvent::SentenceEnd {
                                                sentence_idx: next_owner_to_emit,
                                            })
                                            .map_err(|_| TtsError::Cancelled)?;
                                        next_owner_to_emit += 1;
                                    }
                                    patch_tx
                                        .send(BatchPatchEvent::Patch {
                                            sentence_idx: owner,
                                            patch,
                                        })
                                        .map_err(|_| TtsError::Cancelled)
                                }
                                BatchPatchEvent::SentenceEnd {
                                    sentence_idx: seg_idx,
                                } => {
                                    let seg = &batch_plan.segments[seg_idx];
                                    let owner = seg.owner_idx;
                                    while next_owner_to_emit < owner {
                                        patch_tx
                                            .send(BatchPatchEvent::SentenceEnd {
                                                sentence_idx: next_owner_to_emit,
                                            })
                                            .map_err(|_| TtsError::Cancelled)?;
                                        next_owner_to_emit += 1;
                                    }
                                    if seg.is_last_for_owner {
                                        next_owner_to_emit = owner + 1;
                                        patch_tx
                                            .send(BatchPatchEvent::SentenceEnd {
                                                sentence_idx: owner,
                                            })
                                            .map_err(|_| TtsError::Cancelled)
                                    } else {
                                        patch_tx
                                            .send(BatchPatchEvent::SegmentBreak {
                                                sentence_idx: owner,
                                            })
                                            .map_err(|_| TtsError::Cancelled)
                                    }
                                }
                                BatchPatchEvent::SegmentBreak { .. } => Ok(()),
                            },
                        )
                        .and_then(|_| {
                            while next_owner_to_emit < total_owners {
                                patch_tx
                                    .send(BatchPatchEvent::SentenceEnd {
                                        sentence_idx: next_owner_to_emit,
                                    })
                                    .map_err(|_| TtsError::Cancelled)?;
                                next_owner_to_emit += 1;
                            }
                            Ok(())
                        });
                    if ar_res.is_err() {
                        failed.store(true, Ordering::Release);
                    }
                    drop(ar_pool);
                    drop(patch_tx);

                    let voc_res = voc_handle.join().unwrap_or_else(|_| {
                        Err(TtsError::Internal("AudioVAE B=4 thread panicked".into()))
                    });
                    match (ar_res, voc_res) {
                        (Err(TtsError::Cancelled), Err(err)) => Err(err),
                        (ar, voc) => ar.and(voc),
                    }
                });

                match res {
                    Ok(()) => {
                        let _ = send_batch_cancellable(&tx, BatchStreamItem::Done, &cancel_worker);
                    }
                    Err(e) => {
                        let _ =
                            send_batch_cancellable(&tx, BatchStreamItem::Error(e), &cancel_worker);
                    }
                }
            })
            .map_err(|e| TtsError::Internal(format!("spawn voxcpm15-batch4 failed: {e}")))?;

        let mut stream = BatchChannelStream::new(rx, cancel, worker);
        stream.start = Some(start_tx);
        stream.runway = runway;
        Ok(Box::new(stream))
    }
}

pub(super) const MAX_BATCH_SEGMENT_CHARS: usize = 96;

pub(super) struct PlannedBatchSegment {
    pub(super) owner_idx: usize,
    pub(super) text: String,
    pub(super) is_last_for_owner: bool,
}

pub(super) struct PlannedBatch {
    pub(super) segments: Vec<PlannedBatchSegment>,
}

/// Preprocess caller batch sentences through `split_sentences` and cap each segment to
/// `MAX_BATCH_SEGMENT_CHARS` so empty/punctuation-only items emit 0 patches and oversized items
/// never overflow the B=4 KV cache.
pub(super) fn plan_batch_segments(sentences: &[String]) -> PlannedBatch {
    let mut segments = Vec::new();
    for (owner_idx, raw) in sentences.iter().enumerate() {
        let mut owner_parts: Vec<String> = Vec::new();
        for piece in crate::text_frontend::split_sentences(raw) {
            let trimmed = piece.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.chars().count() <= MAX_BATCH_SEGMENT_CHARS {
                owner_parts.push(trimmed.to_owned());
            } else {
                // Hard char-boundary split for abnormally long unpunctuated runs.
                let mut start_byte = 0usize;
                let mut count = 0usize;
                for (byte_idx, _) in trimmed.char_indices() {
                    if count == MAX_BATCH_SEGMENT_CHARS {
                        let chunk = trimmed[start_byte..byte_idx].trim();
                        if !chunk.is_empty() {
                            owner_parts.push(chunk.to_owned());
                        }
                        start_byte = byte_idx;
                        count = 0;
                    }
                    count += 1;
                }
                let tail = trimmed[start_byte..].trim();
                if !tail.is_empty() {
                    owner_parts.push(tail.to_owned());
                }
            }
        }
        let n = owner_parts.len();
        for (i, text) in owner_parts.into_iter().enumerate() {
            segments.push(PlannedBatchSegment {
                owner_idx,
                text,
                is_last_for_owner: i + 1 == n,
            });
        }
    }
    PlannedBatch { segments }
}

/// Replay exactly the same owner-local cuts for optional reader-side alignment.
pub(crate) fn batch_alignment_segments(raw: &str) -> Vec<String> {
    plan_batch_segments(&[raw.to_owned()])
        .segments
        .into_iter()
        .map(|segment| segment.text)
        .collect()
}

pub(crate) enum BatchStreamItem {
    Pcm {
        sentence_idx: u32,
        bytes: Vec<u8>,
        sentence_done: bool,
    },
    Done,
    Error(TtsError),
}

// Cancelling the token alone leaves the stream's start sender connected.
pub(super) fn wait_for_batch_start(start: &mpsc::Receiver<()>, cancel: &CancelToken) -> bool {
    while !cancel.is_cancelled() {
        match start.recv_timeout(std::time::Duration::from_millis(20)) {
            Ok(()) => return true,
            Err(mpsc::RecvTimeoutError::Disconnected) => return false,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
        }
    }
    false
}

pub(super) fn send_batch_cancellable(
    tx: &mpsc::SyncSender<BatchStreamItem>,
    mut item: BatchStreamItem,
    cancel: &CancelToken,
) -> bool {
    loop {
        if cancel.is_cancelled() && !matches!(item, BatchStreamItem::Error(_)) {
            return false;
        }
        match tx.try_send(item) {
            Ok(()) => return true,
            Err(mpsc::TrySendError::Full(back)) => {
                if cancel.is_cancelled() {
                    return false;
                }
                item = back;
                std::thread::sleep(std::time::Duration::from_millis(8));
            }
            Err(mpsc::TrySendError::Disconnected(_)) => return false,
        }
    }
}

pub(crate) struct BatchChannelStream {
    pub(super) start: Option<mpsc::Sender<()>>,
    runway: Arc<scheduler::PlaybackRunway>,
    pub(super) rx: Option<mpsc::Receiver<BatchStreamItem>>,
    cancel: CancelToken,
    pub(super) worker: Option<std::thread::JoinHandle<()>>,
    pending: Option<(u32, Vec<u8>, usize, bool)>,
    finished: bool,
}

impl BatchChannelStream {
    pub(crate) fn new(
        rx: mpsc::Receiver<BatchStreamItem>,
        cancel: CancelToken,
        worker: std::thread::JoinHandle<()>,
    ) -> Self {
        Self {
            start: None,
            runway: Arc::default(),
            rx: Some(rx),
            cancel,
            worker: Some(worker),
            pending: None,
            finished: false,
        }
    }
}

impl Drop for BatchChannelStream {
    fn drop(&mut self) {
        self.cancel.cancel();
        // Drop receiver first so a worker blocked on channel send wakes immediately on disconnect.
        drop(self.start.take());
        drop(self.rx.take());
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl crate::BatchPcmStream for BatchChannelStream {
    fn report_runway(&mut self, seconds: f64) {
        self.runway.report(seconds);
    }

    fn read_pcm_into(
        &mut self,
        out_buf: &mut [u8],
    ) -> Result<Option<crate::BatchChunkMeta>, TtsError> {
        if self.finished {
            return Ok(None);
        }
        if out_buf.len() < AUDIO_BYTES_PER_SAMPLE {
            return Err(TtsError::InvalidArgument(
                "output buffer smaller than one PCM16 sample".into(),
            ));
        }

        if let Some(start) = self.start.take() {
            let _ = start.send(());
        }
        loop {
            if self.cancel.is_cancelled() {
                self.finished = true;
                self.pending = None;
                return Err(TtsError::Cancelled);
            }

            if let Some((sentence_idx, bytes, offset, item_done)) = self.pending.take() {
                let remaining = bytes.len().saturating_sub(offset);
                let max_even = out_buf.len() & !1;
                let take = remaining.min(max_even) & !1;
                if take > 0 {
                    out_buf[..take].copy_from_slice(&bytes[offset..offset + take]);
                }
                let next_offset = offset + take;
                let fully_drained = next_offset >= bytes.len();
                if !fully_drained {
                    self.pending = Some((sentence_idx, bytes, next_offset, item_done));
                }
                return Ok(Some(crate::BatchChunkMeta {
                    bytes_written: take as u32,
                    sentence_index: sentence_idx,
                    sentence_done: item_done && fully_drained,
                    is_final: false,
                }));
            }

            let Some(rx) = self.rx.as_ref() else {
                self.finished = true;
                return Err(TtsError::Internal(
                    "batch stream receiver already closed".into(),
                ));
            };

            match rx.recv_timeout(std::time::Duration::from_millis(20)) {
                Ok(BatchStreamItem::Pcm {
                    sentence_idx,
                    bytes,
                    sentence_done,
                }) => {
                    self.pending = Some((sentence_idx, bytes, 0, sentence_done));
                }
                Ok(BatchStreamItem::Done) => {
                    self.finished = true;
                    return Ok(Some(crate::BatchChunkMeta {
                        bytes_written: 0,
                        sentence_index: 0,
                        sentence_done: false,
                        is_final: true,
                    }));
                }
                Ok(BatchStreamItem::Error(e)) => {
                    self.finished = true;
                    return Err(e);
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    self.finished = true;
                    if self.cancel.is_cancelled() {
                        return Err(TtsError::Cancelled);
                    }
                    return Err(TtsError::Internal(
                        "batch worker exited unexpectedly".into(),
                    ));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
            }
        }
    }
}
