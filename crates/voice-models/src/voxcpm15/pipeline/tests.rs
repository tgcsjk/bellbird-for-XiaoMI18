use super::anchor::{
    canonical_anchor_text, select_cold_anchor_candidate_with, ColdAnchorPolicy,
    CANONICAL_BUILTIN_ANCHOR_TEXT, COLD_ANCHOR_SEED_OFFSETS, MIN_BUILTIN_ANCHOR_PATCHES,
};
use super::batch::{
    plan_batch_segments, wait_for_batch_start, BatchChannelStream, BatchStreamItem,
    PlannedBatchSegment, MAX_BATCH_SEGMENT_CHARS,
};
use super::custom_voices::{
    create_voice_from_style_impl, load_builtin_anchors_into_cache, load_custom_voices_into_cache,
};
use super::resident::BuiltinAnchorGate;
use super::super::voice_cache::{canonicalize_patches_f16, save_vcache};
use super::super::{
    prompt_cache_key, VoxCpmTokenizer, MAX_STYLE_PROMPT_CACHE_ENTRIES, STYLE_PROMPT_KEY_SEP,
};
use super::*;
use crate::voice_store::{
    load_all_custom_anchor_metas, load_custom_anchor_wav, save_anchor_wav_atomic,
    save_builtin_anchor_wav_atomic,
};
use crate::BatchPcmStream;

#[test]
fn cancelling_before_first_read_releases_worker_with_stream_alive() {
    let cancel = CancelToken::new();
    let worker_cancel = cancel.clone();
    let (start, wait) = mpsc::channel();
    let (tx, rx) = mpsc::sync_channel(1);
    let worker = std::thread::spawn(move || {
        assert!(!wait_for_batch_start(&wait, &worker_cancel));
        drop(tx);
    });
    let mut stream = BatchChannelStream::new(rx, cancel.clone(), worker);
    stream.start = Some(start);

    let output = stream.rx.as_ref().unwrap();
    assert!(matches!(
        output.recv_timeout(std::time::Duration::from_millis(50)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    cancel.cancel();
    assert!(matches!(
        output.recv_timeout(std::time::Duration::from_secs(2)),
        Err(mpsc::RecvTimeoutError::Disconnected)
    ));
    stream.worker.take().unwrap().join().unwrap();
    assert!(matches!(
        stream.read_pcm_into(&mut [0; 2]),
        Err(TtsError::Cancelled)
    ));
}

#[test]
fn dropping_before_first_read_releases_waiting_worker() {
    let (start, wait) = mpsc::channel();
    let (tx, rx) = mpsc::sync_channel(1);
    let worker = std::thread::spawn(move || {
        assert!(wait.recv().is_err());
        drop(tx);
    });
    let mut stream = BatchChannelStream::new(rx, CancelToken::new(), worker);
    stream.start = Some(start);
    drop(stream);
}

#[test]
fn batch_channel_stream_propagates_cancel_error_and_panic() {
    // 1. External CancelToken -> MUST return Err(TtsError::Cancelled), never Ok(is_final=true).
    {
        let cancel = CancelToken::new();
        let (_tx, rx) = mpsc::sync_channel::<BatchStreamItem>(4);
        let worker = std::thread::spawn(|| {});
        let mut stream = BatchChannelStream::new(rx, cancel.clone(), worker);
        cancel.cancel();
        let mut buf = [0u8; 64];
        assert_eq!(stream.read_pcm_into(&mut buf), Err(TtsError::Cancelled));
    }

    // 2. Worker sending BatchStreamItem::Error(Cancelled) -> MUST return Err(Cancelled).
    {
        let cancel = CancelToken::new();
        let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(4);
        let worker = std::thread::spawn(move || {
            let _ = tx.send(BatchStreamItem::Error(TtsError::Cancelled));
        });
        let mut stream = BatchChannelStream::new(rx, cancel, worker);
        let mut buf = [0u8; 64];
        assert_eq!(stream.read_pcm_into(&mut buf), Err(TtsError::Cancelled));
    }

    // 3. Worker error -> propagates Err(Internal).
    {
        let cancel = CancelToken::new();
        let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(4);
        let worker = std::thread::spawn(move || {
            let _ = tx.send(BatchStreamItem::Error(TtsError::Internal(
                "decoder failed".into(),
            )));
        });
        let mut stream = BatchChannelStream::new(rx, cancel, worker);
        let mut buf = [0u8; 64];
        assert!(matches!(
            stream.read_pcm_into(&mut buf),
            Err(TtsError::Internal(msg)) if msg.contains("decoder failed")
        ));
    }

    // 4. Unexpected worker panic/disconnect without Done -> MUST return Err(Internal), never Ok(is_final=true).
    {
        let cancel = CancelToken::new();
        let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(4);
        let worker = std::thread::spawn(move || {
            let _tx = tx;
            panic!("simulated batch worker panic");
        });
        let mut stream = BatchChannelStream::new(rx, cancel, worker);
        let mut buf = [0u8; 64];
        assert!(matches!(
            stream.read_pcm_into(&mut buf),
            Err(TtsError::Internal(msg)) if msg.contains("exited unexpectedly")
        ));
    }

    // 5. Drop unblocks a worker stuck on a full SyncSender without deadlocking.
    {
        let cancel = CancelToken::new();
        let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(1);
        tx.send(BatchStreamItem::Pcm {
            sentence_idx: 0,
            bytes: vec![1, 2, 3, 4],
            sentence_done: false,
        })
        .unwrap();
        let worker = std::thread::spawn(move || {
            // Blocks until receiver is dropped in BatchChannelStream::drop!
            let _ = tx.send(BatchStreamItem::Pcm {
                sentence_idx: 0,
                bytes: vec![5, 6, 7, 8],
                sentence_done: true,
            });
        });
        let stream = BatchChannelStream::new(rx, cancel, worker);
        drop(stream);
    }
}

#[test]
fn empty_prompt_tokens_guard_catches_audio_start_only_tokens() {
    // encode_tts_prompt("") still appends VOXCPM15_AUDIO_START_TOKEN (101) with text_len=0.
    assert!(super::super::is_empty_prompt_tokens(&[101], 0));
    assert!(super::super::is_empty_prompt_tokens(&[], 0));
    assert!(!super::super::is_empty_prompt_tokens(&[42, 101], 1));
}

#[test]
fn plan_batch_segments_skips_empty_punctuation_and_splits_oversized() {
    let oversized = "甲".repeat(250);
    let inputs = vec![
        "你好世界。".to_string(),
        "...".to_string(),
        "！？   ".to_string(),
        "".to_string(),
        oversized,
        "再见。".to_string(),
    ];
    let plan = plan_batch_segments(&inputs);

    // Indices 1, 2, 3 (punctuation/empty) must produce ZERO segments (no gibberish).
    assert!(plan.segments.iter().all(|s| !matches!(s.owner_idx, 1..=3)));
    assert_eq!(plan.segments[0].owner_idx, 0);
    assert!(plan.segments[0].is_last_for_owner);

    // Oversized index 4 must be split into multiple bounded segments, with only the last marked final.
    let owner4: Vec<&PlannedBatchSegment> =
        plan.segments.iter().filter(|s| s.owner_idx == 4).collect();
    assert!(owner4.len() >= 3);
    assert!(owner4
        .iter()
        .all(|s| s.text.chars().count() <= MAX_BATCH_SEGMENT_CHARS));
    for (i, seg) in owner4.iter().enumerate() {
        assert_eq!(seg.is_last_for_owner, i + 1 == owner4.len());
    }

    let last = plan.segments.last().unwrap();
    assert_eq!(last.owner_idx, 5);
    assert!(last.is_last_for_owner);
}

fn tiny_shared_cache() -> VoxCpmSharedCache {
    let json = r#"{
        "added_tokens": [{"id": 0, "content": "<unk>", "special": true}],
        "model": {"type": "BPE", "unk_token": "<unk>", "vocab": {"<unk>": 0, "a": 1}, "merges": []}
    }"#;
    let tok = VoxCpmTokenizer::from_json_bytes(json.as_bytes()).expect("parse tiny tokenizer");
    VoxCpmSharedCache::with_tokenizer(tok)
}

#[test]
fn custom_voice_snapshot_rejects_missing_prompt_and_disallows_ghost_publish() {
    let shared = tiny_shared_cache();
    let builtin = vec![VoiceInfo {
        voice_id: "voxcpm_default".into(),
        display_name: "Default".into(),
        language_tag: "zh-CN".into(),
        preview_text: "hello".into(),
    }];
    let custom_id = "custom_0123456789abcdef";
    assert!(is_valid_custom_voice_id(custom_id));
    let custom_voices = std::sync::RwLock::new(vec![StoredVoiceMeta {
        schema_version: ANCHOR_SCHEMA_VERSION,
        origin: Default::default(),
        voice_id: custom_id.into(),
        display_name: "Test Custom".into(),
        language_tag: "zh-CN".into(),
        preview_text: "hello".into(),
        created_at_ms: 1,
        transcript: None,
    }]);

    // 1. Built-in voice on cold start is allowed with None prompt and may publish cold-start lock.
    let (builtin_key, builtin_snap) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        "voxcpm_default",
        VoiceAnchorMode::LockedVoice,
        None,
    )
    .expect("built-in voice should resolve");
    assert_eq!(builtin_key, "voxcpm_default");
    assert!(builtin_snap.is_none());
    let candidate = VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![0.25f32; 8]],
        cached_feat_embeds: None,
        encoder_normalized: false,
    };
    assert!(shared
        .publish_prompt("voxcpm_default", candidate.clone())
        .is_some());
    assert!(shared.get_prompt("voxcpm_default").is_some());

    // 2. Custom voice listed in metadata but missing its enrolled prompt MUST fail with UnknownVoice
    //    rather than synthesizing a random speaker!
    let missing_err = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        custom_id,
        VoiceAnchorMode::LockedVoice,
        None,
    )
    .expect_err("custom voice without prompt must fail");
    assert!(matches!(missing_err, TtsError::UnknownVoice(ref id) if id == custom_id));

    // 3. Cold-start publish_prompt MUST refuse custom voice IDs (both direct and style-scoped)
    //    so concurrent deletion cannot resurrect an orphaned ghost prompt.
    assert!(shared.publish_prompt(custom_id, candidate.clone()).is_none());
    let forged_style_key = format!("{custom_id}{STYLE_PROMPT_KEY_SEP}fast");
    assert!(shared
        .publish_prompt(&forged_style_key, candidate.clone())
        .is_none());
    assert!(shared.get_prompt(custom_id).is_none());
    assert!(shared.get_prompt(&forged_style_key).is_none());

    // 4. Enrolled custom voice snapshots its prompt synchronously; deleting it afterwards
    //    keeps the in-flight snapshot intact and never leaks a ghost prompt back into cache.
    shared.set_prompt(custom_id, candidate.clone());
    let (custom_key, custom_opt) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        custom_id,
        VoiceAnchorMode::LockedVoice,
        Some("语速很快"),
    )
    .expect("enrolled custom voice should snapshot");
    assert_eq!(custom_key, custom_id);
    let (custom_ver, custom_snap) = custom_opt.expect("custom voice prompt must be Some");
    assert_eq!(custom_snap.prompt_patches, candidate.prompt_patches);

    // Simulate concurrent delete_custom_voice:
    custom_voices.write().unwrap().clear();
    shared.remove_prompt(custom_id);
    // Any subsequent request fails with UnknownVoice, and update/publish cannot resurrect it.
    assert!(matches!(
        snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            custom_id,
            VoiceAnchorMode::LockedVoice,
            None,
        ),
        Err(TtsError::UnknownVoice(_))
    ));
    assert!(!shared.set_prompt_embeds_if_present(custom_id, custom_ver, vec![1.0; 4]));
    assert!(shared.publish_prompt(custom_id, candidate).is_none());
    assert!(shared.get_prompt(custom_id).is_none());
}

#[test]
fn replacing_same_id_custom_voice_rejects_stale_prompt_embeds() {
    let shared = tiny_shared_cache();
    let builtin = vec![VoiceInfo {
        voice_id: "voxcpm_default".into(),
        display_name: "Default".into(),
        language_tag: "zh-CN".into(),
        preview_text: "hello".into(),
    }];
    let custom_id = "custom_abcdef0123456789";
    let custom_voices = std::sync::RwLock::new(vec![StoredVoiceMeta {
        schema_version: ANCHOR_SCHEMA_VERSION,
        origin: Default::default(),
        voice_id: custom_id.into(),
        display_name: "Voice A".into(),
        language_tag: "zh-CN".into(),
        preview_text: "hello".into(),
        created_at_ms: 1,
        transcript: None,
    }]);

    let prompt_v1 = VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![0.1f32; 8]],
        cached_feat_embeds: None,
        encoder_normalized: false,
    };
    shared.set_prompt(custom_id, prompt_v1.clone());
    let (_, snap_opt1) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        custom_id,
        VoiceAnchorMode::LockedVoice,
        None,
    )
    .expect("v1 should snapshot");
    let (ver1, snap1) = snap_opt1.expect("v1 prompt present");
    assert_eq!(snap1.prompt_patches, prompt_v1.prompt_patches);

    // Simulate reloading another voice directory containing a different voice under the same ID.
    let prompt_v2 = VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![0.9f32; 8]],
        cached_feat_embeds: None,
        encoder_normalized: false,
    };
    shared.set_prompt(custom_id, prompt_v2.clone());

    // Stale in-flight embeddings from v1 MUST be rejected and MUST NOT poison v2!
    assert!(!shared.set_prompt_embeds_if_present(custom_id, ver1, vec![1.0f32; 4]));
    let after_stale = shared
        .get_prompt(custom_id)
        .expect("v2 prompt must still be present");
    assert_eq!(after_stale.prompt_patches, prompt_v2.prompt_patches);
    assert!(after_stale.cached_feat_embeds.is_none());

    // Fresh embeddings matching v2's version MUST be accepted.
    let (_, snap_opt2) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        custom_id,
        VoiceAnchorMode::LockedVoice,
        None,
    )
    .expect("v2 should snapshot");
    let (ver2, snap2) = snap_opt2.expect("v2 prompt present");
    assert!(ver2 > ver1);
    shared.store_health(custom_id, ver1, (-90., 128, false));
    assert_eq!(shared.health(custom_id, ver2), None);
    shared.store_health(custom_id, ver2, (-19., 0, true));
    assert_eq!(shared.health(custom_id, ver2), Some((-19., 0, true)));
    assert_eq!(snap2.prompt_patches, prompt_v2.prompt_patches);
    assert!(shared.set_prompt_embeds_if_present(custom_id, ver2, vec![2.0f32; 4]));
    let after_fresh = shared
        .get_prompt(custom_id)
        .expect("v2 prompt must still be present");
    assert_eq!(after_fresh.cached_feat_embeds, Some(vec![2.0f32; 4]));
}

#[test]
fn cold_start_voice_design_encodes_control_without_inflating_target_text_len() {
    let json = r#"{
        "added_tokens": [{"id": 0, "content": "<unk>", "special": true}],
        "model": {
            "type": "BPE",
            "unk_token": "<unk>",
            "vocab": {
                "<unk>": 0,
                "▁": 2,
                "(": 3,
                ")": 4,
                "甜": 5,
                "美": 6,
                "你": 7,
                "好": 8,
                "▁(": 9,
                "▁你": 10
            },
            "merges": ["▁ (", "▁ 你"]
        }
    }"#;
    let tok = VoxCpmTokenizer::from_json_bytes(json.as_bytes()).expect("parse tokenizer");

    let control_tokens = tok.encode_control_tag("甜美");
    assert!(!control_tokens.is_empty());
    let (after_tokens, after_text_len) = tok.encode_tts_prompt_after_control("你好");
    assert_eq!(after_text_len, 2);
    assert_eq!(
        after_tokens.last().copied(),
        Some(super::super::VOXCPM15_AUDIO_START_TOKEN)
    );

    // VoxCPM2 cold start injects `[control_tokens..., target_tokens...]` while keeping
    // `target_text_len` equal to the spoken text length only.
    let (v2_tokens, v2_text_len) =
        super::super::encode_cold_start_prompt_tokens(&tok, true, "你好", Some("甜美"));
    assert_eq!(v2_text_len, after_text_len);
    assert_eq!(v2_tokens.len(), control_tokens.len() + after_tokens.len());
    assert_eq!(&v2_tokens[..control_tokens.len()], &control_tokens[..]);
    assert_eq!(&v2_tokens[control_tokens.len()..], &after_tokens[..]);

    // VoxCPM 1.5 MUST ignore style_control and match plain `encode_tts_prompt`.
    let plain = tok.encode_tts_prompt("你好");
    let v15 = super::super::encode_cold_start_prompt_tokens(&tok, false, "你好", Some("甜美"));
    assert_eq!(v15, plain);

    // Empty sentence with non-empty style_control still yields `target_text_len == 0`
    // so `is_empty_prompt_tokens` rejects it cleanly.
    let (empty_tokens, empty_len) =
        super::super::encode_cold_start_prompt_tokens(&tok, true, "", Some("甜美"));
    assert_eq!(empty_len, 0);
    assert!(super::super::is_empty_prompt_tokens(&empty_tokens, empty_len));

    // Punctuation-only control sanitizes to empty and falls back to plain prompt.
    let blank_ctrl =
        super::super::encode_cold_start_prompt_tokens(&tok, true, "你好", Some(" () "));
    assert_eq!(blank_ctrl, plain);
}

#[test]
fn preview_audio_and_prompt_evict_atomically_and_remove_by_version() {
    let shared = tiny_shared_cache();
    let keys: Vec<String> = ["温柔", "低沉", "清脆", "温暖", "明亮"]
        .iter()
        .map(|s| prompt_cache_key("voxcpm_default", false, Some(s)))
        .collect();
    let prompt = VoxCpmVoicePrompt {
        origin: AnchorOrigin::Designed,
        prompt_text: String::new(),
        prompt_patches: vec![vec![0.5]],
        cached_feat_embeds: Some(vec![0.25]),
        encoder_normalized: true,
    };
    shared
        .publish_anchor(&keys[0], prompt.clone(), Some((vec![7], true)))
        .unwrap();
    shared
        .publish_anchor(&keys[0], prompt.clone(), Some((vec![9], false)))
        .unwrap();
    let (ver0, saved, pcm, stopped) = shared.cached_design(&keys[0]).unwrap();
    assert_eq!(saved.prompt_patches, prompt.prompt_patches);
    assert_eq!(pcm, [7]);
    assert!(stopped);
    assert!(shared.cached_design("voxcpm_default").is_none());

    // Publishing more than MAX_DESIGN_AUDIO_CACHE_ENTRIES (4) evicts the oldest entry
    // atomically (both latent prompt and PCM) so replay never observes a latent-only orphan.
    for (idx, k) in keys.iter().enumerate().skip(1) {
        shared
            .publish_anchor(k, prompt.clone(), Some((vec![idx as i16], true)))
            .unwrap();
    }
    assert!(shared.cached_design(&keys[0]).is_none());
    assert!(shared.get_prompt(&keys[0]).is_none());
    for k in &keys[1..] {
        assert!(shared.cached_design(k).is_some());
    }

    // Version-checked removal ignores stale versions and removes matching entries cleanly.
    let (ver1, _, _, _) = shared.cached_design(&keys[1]).unwrap();
    assert!(!shared.remove_design_if_version(&keys[1], ver0));
    assert!(shared.cached_design(&keys[1]).is_some());
    assert!(shared.remove_design_if_version(&keys[1], ver1));
    assert!(shared.cached_design(&keys[1]).is_none());
    assert!(shared.get_prompt(&keys[1]).is_none());

    shared.set_prompt(&keys[2], prompt);
    assert!(shared.cached_design(&keys[2]).is_none());
}

#[test]
fn cold_anchor_policy_retries_decode_and_encoder_rejection_and_rejects_unhealthy_design() {
    let cancel = CancelToken::new();
    let pd = 8usize;
    let valid_patches = || vec![vec![0.25f32; pd]; MIN_BUILTIN_ANCHOR_PATCHES];
    let reencoded_patches = || vec![vec![0.5f32; pd]; MIN_BUILTIN_ANCHOR_PATCHES];
    let sr = 48_000.0f32;
    let healthy_wave: Vec<f32> = (0..4800)
        .map(|i| {
            (0.12 * std::f32::consts::SQRT_2)
                * (2.0 * std::f32::consts::PI * 220.0 * (i as f32) / sr).sin()
        })
        .collect();
    let whisper_wave: Vec<f32> = (0..4800)
        .map(|i| 0.008 * (2.0 * std::f32::consts::PI * 220.0 * (i as f32) / sr).sin())
        .collect();

    // 1. RequireHealthy retries after decode failure instead of faking is_healthy=true.
    let mut gen_calls = 0usize;
    let mut decode_calls = 0usize;
    let chosen = select_cold_anchor_candidate_with(
        true,
        pd,
        42,
        30,
        ColdAnchorPolicy::RequireHealthy,
        true,
        &cancel,
        |_| {
            gen_calls += 1;
            Ok((valid_patches(), MIN_BUILTIN_ANCHOR_PATCHES, true))
        },
        |_| {
            decode_calls += 1;
            if decode_calls == 1 {
                Err(TtsError::Internal("synthetic decode error".into()))
            } else {
                Ok(healthy_wave.clone())
            }
        },
        |_| Ok(Some(reencoded_patches())),
    )
    .expect("second seed should recover after decode failure");
    assert_eq!(gen_calls, 2);
    assert_eq!(decode_calls, 2);
    assert!(chosen.health.is_healthy);
    assert!(chosen.encoder_normalized);
    assert!(chosen.pcm.is_some());

    // 2. RequireHealthy retries when waveform passes health but encoder verification rejects
    //    (e.g. insufficient voiced duration after VAD trimming).
    let mut enc_attempts = 0usize;
    let recovered = select_cold_anchor_candidate_with(
        true,
        pd,
        42,
        30,
        ColdAnchorPolicy::RequireHealthy,
        true,
        &cancel,
        |_| Ok((valid_patches(), MIN_BUILTIN_ANCHOR_PATCHES, true)),
        |_| Ok(healthy_wave.clone()),
        |_| {
            enc_attempts += 1;
            if enc_attempts == 1 {
                Ok(None)
            } else {
                Ok(Some(reencoded_patches()))
            }
        },
    )
    .expect("second seed should recover after encoder rejection");
    assert_eq!(enc_attempts, 2);
    assert!(recovered.encoder_normalized);

    // 3. RequireHealthy rejects when all seeds decode to unhealthy audio.
    let mut unhealthy_attempts = 0usize;
    let err = select_cold_anchor_candidate_with(
        true,
        pd,
        42,
        30,
        ColdAnchorPolicy::RequireHealthy,
        true,
        &cancel,
        |_| {
            unhealthy_attempts += 1;
            Ok((valid_patches(), MIN_BUILTIN_ANCHOR_PATCHES, true))
        },
        |_| Ok(whisper_wave.clone()),
        |_| Ok(Some(reencoded_patches())),
    )
    .err()
    .expect("unhealthy voice design must be rejected");
    assert_eq!(unhealthy_attempts, COLD_ANCHOR_SEED_OFFSETS.len());
    assert!(matches!(err, TtsError::Internal(_)));

    // 4. RequireHealthy rejects when all seeds fail decode (never leaks unverified anchor).
    let decode_err = select_cold_anchor_candidate_with(
        true,
        pd,
        42,
        30,
        ColdAnchorPolicy::RequireHealthy,
        false,
        &cancel,
        |_| Ok((valid_patches(), MIN_BUILTIN_ANCHOR_PATCHES, true)),
        |_| Err(TtsError::Internal("decode failed".into())),
        |_| Ok(None),
    )
    .err()
    .expect("decode failure across all seeds must fail under RequireHealthy");
    assert!(matches!(decode_err, TtsError::Internal(_)));

    // 5. FailOpen preserves built-in fallback when decode fails on first attempt.
    let fail_open = select_cold_anchor_candidate_with(
        true,
        pd,
        42,
        30,
        ColdAnchorPolicy::FailOpen,
        true,
        &cancel,
        |_| Ok((valid_patches(), MIN_BUILTIN_ANCHOR_PATCHES, true)),
        |_| Err(TtsError::Internal("decode failed".into())),
        |_| Ok(None),
    )
    .expect("FailOpen keeps fallback patches on decode error");
    assert!(fail_open.pcm.is_none());
    assert!(!fail_open.encoder_normalized);
}

#[test]
fn style_prompt_cache_keys_isolate_text_only_roles_and_evict_bounded() {
    let shared = tiny_shared_cache();
    let builtin = vec![VoiceInfo {
        voice_id: "voxcpm_default".into(),
        display_name: "Default".into(),
        language_tag: "zh-CN".into(),
        preview_text: "hello".into(),
    }];
    let custom_id = "custom_0011223344556677";
    let custom_voices = std::sync::RwLock::new(vec![StoredVoiceMeta {
        schema_version: ANCHOR_SCHEMA_VERSION,
        origin: Default::default(),
        voice_id: custom_id.into(),
        display_name: "Cloned".into(),
        language_tag: "zh-CN".into(),
        preview_text: "hello".into(),
        created_at_ms: 1,
        transcript: None,
    }]);

    let make_prompt = |val: f32| VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![val; 8]],
        cached_feat_embeds: None,
        encoder_normalized: false,
    };

    // Enroll custom voice and publish base neutral voice anchor.
    shared.set_prompt(custom_id, make_prompt(9.0));
    shared
        .publish_prompt("voxcpm_default", make_prompt(0.5))
        .expect("base voice publish");

    // Under normal LockedVoice mode, built-in presets with non-empty control prompts MUST
    // keep `"voxcpm_default"` and reuse the locked base anchor (never drawing a random speaker).
    for preset in [
        "语速偏快，自然流畅",
        "语速很快，紧凑利落",
        "沉稳克制，语调低沉舒缓",
        "温柔舒缓，娓娓道来",
    ] {
        let (locked_key, locked_snap) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            "voxcpm_default",
            VoiceAnchorMode::LockedVoice,
            Some(preset),
        )
        .unwrap();
        assert_eq!(locked_key, "voxcpm_default");
        assert_eq!(
            locked_snap.expect("must hit locked base anchor").1.prompt_patches[0][0],
            0.5
        );
    }

    // Under explicit VoiceDesignPreview mode, two distinct text-only Voice Design styles get
    // distinct keys and never collide with each other or pollute `"voxcpm_default"`.
    let (girl_key, girl_snap) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        "voxcpm_default",
        VoiceAnchorMode::VoiceDesignPreview,
        Some("年轻甜美少女，嗓音清脆软萌"),
    )
    .unwrap();
    let (uncle_key, uncle_snap) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        "voxcpm_default",
        VoiceAnchorMode::VoiceDesignPreview,
        Some("沉稳中年男声，低沉磁性"),
    )
    .unwrap();
    assert_ne!(girl_key, "voxcpm_default");
    assert_ne!(uncle_key, "voxcpm_default");
    assert_ne!(girl_key, uncle_key);
    assert!(girl_snap.is_none());
    assert!(uncle_snap.is_none());

    shared
        .publish_prompt(&girl_key, make_prompt(1.0))
        .expect("publish girl");
    shared
        .publish_prompt(&uncle_key, make_prompt(2.0))
        .expect("publish uncle");

    assert_eq!(
        shared.get_prompt("voxcpm_default").unwrap().prompt_patches[0][0],
        0.5
    );
    assert_eq!(
        shared.get_prompt(&girl_key).unwrap().prompt_patches[0][0],
        1.0
    );
    assert_eq!(
        shared.get_prompt(&uncle_key).unwrap().prompt_patches[0][0],
        2.0
    );

    // Custom voice ignores explicit style_control for cache key derivation.
    assert_eq!(
        prompt_cache_key(custom_id, true, Some("年轻甜美少女")),
        custom_id
    );

    // Publish more than MAX_STYLE_PROMPT_CACHE_ENTRIES dynamic style keys; oldest style keys
    // are evicted, while newest stay and base + custom prompts are NEVER evicted.
    let mut keys = vec![girl_key.clone(), uncle_key.clone()];
    let extra = MAX_STYLE_PROMPT_CACHE_ENTRIES + 3;
    for i in 0..extra {
        let k = prompt_cache_key("voxcpm_default", false, Some(&format!("风格样本{i}")));
        shared
            .publish_prompt(&k, make_prompt(100.0 + i as f32))
            .expect("publish dynamic style");
        keys.push(k);
    }

    // Total inserted = 2 + (16 + 3) = 21 -> oldest 5 style keys must be evicted.
    let evicted = keys.len() - MAX_STYLE_PROMPT_CACHE_ENTRIES;
    for k in &keys[..evicted] {
        assert!(
            shared.get_prompt(k).is_none(),
            "expected oldest style key {k} to be evicted"
        );
    }
    for k in &keys[evicted..] {
        assert!(
            shared.get_prompt(k).is_some(),
            "expected recent style key {k} to remain cached"
        );
    }
    // Base built-in voice and custom voice MUST still be intact!
    assert_eq!(
        shared.get_prompt("voxcpm_default").unwrap().prompt_patches[0][0],
        0.5
    );
    assert_eq!(
        shared.get_prompt(custom_id).unwrap().prompt_patches[0][0],
        9.0
    );
}

#[test]
fn prefill_bounds_guard_htp_and_cpu_max_seq_without_control_cap_inflation() {
    let cfg = VoxCpmGenerateConfig {
        min_len: 2,
        max_len: 2000,
        retry_badcase_ratio_threshold: 8.5,
        ..Default::default()
    };

    // Short spoken sentence (target_text_len=4) with 24 control tokens (prefill_len=29):
    // cap is computed strictly from target_text_len=4 => (4 * 8.5 + 10) = 44, NOT 29 * 8.5 + 10.
    let max_len_no_ctrl =
        super::super::compute_prefill_effective_max_len(5, 4, &cfg, 2048, Some(256)).unwrap();
    let max_len_with_ctrl =
        super::super::compute_prefill_effective_max_len(29, 4, &cfg, 2048, Some(256)).unwrap();
    assert_eq!(max_len_no_ctrl, 44);
    assert_eq!(max_len_with_ctrl, 44);

    // HTP static KV boundary: `prefill_len + 1 < max_seq` (254 + 1 < 256 OK; 255 + 1 >= 256 Err).
    let edge_ok =
        super::super::compute_prefill_effective_max_len(254, 4, &cfg, 2048, Some(256)).unwrap();
    assert_eq!(edge_ok, 2);
    let edge_err =
        super::super::compute_prefill_effective_max_len(255, 4, &cfg, 2048, Some(256))
            .expect_err("prefill_len=255 must fail when HTP max_seq=256");
    assert!(matches!(edge_err, TtsError::InvalidArgument(_)));

    // CPU RoPE boundary: `prefill_len + 1 < rope_max_seq`.
    let cpu_ok =
        super::super::compute_prefill_effective_max_len(126, 4, &cfg, 128, None).unwrap();
    assert_eq!(cpu_ok, 2);
    let cpu_err = super::super::compute_prefill_effective_max_len(127, 4, &cfg, 128, None)
        .expect_err("prefill_len=127 must fail when rope_max_seq=128");
    assert!(matches!(cpu_err, TtsError::InvalidArgument(_)));
}

#[test]
fn effective_pause_scale_rate_detects_fast_and_brisk_controls_and_honors_speech_rate() {
    // Explicit speech_rate away from 1.0 (both slow 0.8x and fast 1.5x/2.0x) is NEVER overridden.
    assert!((effective_pause_scale_rate(0.8, true, Some("语速很快，紧凑利落")) - 0.8).abs() < 1e-6);
    assert!((effective_pause_scale_rate(0.8, true, Some("fast")) - 0.8).abs() < 1e-6);
    assert!((effective_pause_scale_rate(2.0, true, None) - 2.0).abs() < 1e-6);
    assert!((effective_pause_scale_rate(1.5, true, Some("温柔舒缓")) - 1.5).abs() < 1e-6);
    assert!((effective_pause_scale_rate(1.5, false, Some("语速很快")) - 1.5).abs() < 1e-6);

    // VoxCPM2 native 1.0x fast-pace control cues tighten inter-sentence pauses.
    assert!(
        (effective_pause_scale_rate(1.0, true, Some("语速很快，紧凑利落")) - 1.30).abs()
            < 1e-6
    );
    assert!((effective_pause_scale_rate(1.0, true, Some("fast_crisp")) - 1.30).abs() < 1e-6);
    assert!((effective_pause_scale_rate(1.0, true, Some("fast pace")) - 1.30).abs() < 1e-6);

    // Mild/brisk cues take precedence over substring matches (e.g. `"slightly faster"` -> 1.15).
    assert!(
        (effective_pause_scale_rate(1.0, true, Some("slightly faster")) - 1.15).abs() < 1e-6
    );
    assert!(
        (effective_pause_scale_rate(1.0, true, Some("语速偏快，自然流畅")) - 1.15).abs()
            < 1e-6
    );
    assert!((effective_pause_scale_rate(1.0, true, Some("brisk pace")) - 1.15).abs() < 1e-6);

    // Negation, slow cues, and non-word substrings (`breakfast`/`steadfast`) keep 1.0x pauses.
    for no_boost in [
        "语速不快，自然清晰",
        "不要快，慢慢讲",
        "不要加快",
        "别加快语速",
        "别太快",
        "不太快，平稳读",
        "不急不躁",
        "语速慢一些",
        "温柔舒缓，娓娓道来",
        "not fast, steady",
        "not too fast",
        "don't speak fast",
        "never rush",
        "no fast pace",
        "without fast reading",
        "slow and warm",
        "breakfast narration",
        "steadfast voice",
    ] {
        assert!(
            (effective_pause_scale_rate(1.0, true, Some(no_boost)) - 1.0).abs() < 1e-6,
            "prompt `{no_boost}` should NOT boost pause rate"
        );
    }

    // Neutral prompts and VoxCPM 1.5 keep 1.0x unscaled pauses.
    assert!((effective_pause_scale_rate(1.0, true, None) - 1.0).abs() < 1e-6);
    assert!(
        (effective_pause_scale_rate(1.0, false, Some("语速很快，紧凑利落")) - 1.0).abs()
            < 1e-6
    );

    // End-to-end pause scaling with fast-pace control tightens 180 ms below 140 ms.
    let fast_rate = effective_pause_scale_rate(1.0, true, Some("语速很快，紧凑利落"));
    let fast_pause = scale_pause_ms(180, fast_rate);
    assert!((100..140).contains(&fast_pause), "fast_pause={fast_pause}");
}

#[test]
fn batch4_voice_snapshot_supports_custom_voices_concurrent_delete_and_same_id_reload() {
    let shared = tiny_shared_cache();
    let builtin = vec![VoiceInfo {
        voice_id: "voxcpm_default".into(),
        display_name: "Default".into(),
        language_tag: "zh-CN".into(),
        preview_text: "hello".into(),
    }];
    let custom_id = "custom_fedcba9876543210";
    let custom_voices = std::sync::RwLock::new(vec![StoredVoiceMeta {
        schema_version: ANCHOR_SCHEMA_VERSION,
        origin: Default::default(),
        voice_id: custom_id.into(),
        display_name: "Batch Custom".into(),
        language_tag: "zh-CN".into(),
        preview_text: "hello".into(),
        created_at_ms: 1,
        transcript: None,
    }]);

    // 1. Registered custom voice with enrolled prompt succeeds under B=4 snapshot helper
    //    and ignores control prompt for its cache key (never uses style-scoped key).
    let prompt_v1 = VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![0.42f32; 8]],
        cached_feat_embeds: None,
        encoder_normalized: false,
    };
    shared.set_prompt(custom_id, prompt_v1.clone());
    let (key_b4, snap_b4) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        custom_id,
        VoiceAnchorMode::LockedVoice,
        Some("语速很快，紧凑利落"),
    )
    .expect("enrolled custom voice must resolve for batch4");
    assert_eq!(key_b4, custom_id);
    let (ver1, pr1) = snap_b4.expect("enrolled custom voice must have Some prompt");
    assert_eq!(pr1.prompt_patches, prompt_v1.prompt_patches);

    // 2. Same-ID reload bumps version so stale lazy LocEnc writeback from B=4 worker is rejected.
    let prompt_v2 = VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![0.84f32; 8]],
        cached_feat_embeds: None,
        encoder_normalized: false,
    };
    shared.set_prompt(custom_id, prompt_v2.clone());
    assert!(!shared.set_prompt_embeds_if_present(&key_b4, ver1, vec![1.0f32; 4]));
    assert!(shared.get_prompt(custom_id).unwrap().cached_feat_embeds.is_none());

    // 3. Concurrent delete removes custom voice -> subsequent B=4 snapshot returns UnknownVoice
    //    and cold-start publish_prompt refuses resurrection.
    custom_voices.write().unwrap().clear();
    shared.remove_prompt(custom_id);
    assert!(matches!(
        snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            custom_id,
            VoiceAnchorMode::LockedVoice,
            Some("语速很快"),
        ),
        Err(TtsError::UnknownVoice(ref id)) if id == custom_id
    ));
    assert!(shared.publish_prompt(custom_id, prompt_v2).is_none());

    // 4. Built-in voice under normal B=4 LockedVoice ALWAYS keys by `"voxcpm_default"` even
    //    when modulated by a delivery style control prompt.
    let (b4_builtin_key, b4_builtin_snap) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        "voxcpm_default",
        VoiceAnchorMode::LockedVoice,
        Some("沉稳中年男声"),
    )
    .expect("styled built-in voice resolves");
    assert_eq!(b4_builtin_key, "voxcpm_default");
    assert!(b4_builtin_snap.is_none());
    shared
        .publish_prompt(&b4_builtin_key, prompt_v1)
        .expect("base key publish");
    assert!(shared.get_prompt("voxcpm_default").is_some());
}

#[test]
fn load_builtin_anchors_populates_shared_cache_without_polluting_custom_voices() {
    let dir = std::env::temp_dir().join(format!(
        "bellbird_pipeline_anchor_test_{}_{}",
        std::process::id(),
        now_epoch_ms()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let cache_dir = dir.join("cache");
    let model_fp = [0x42u8; 16];

    let builtin = vec![VoiceInfo {
        voice_id: "voxcpm_default".into(),
        display_name: "VoxCPM2 默认音色 (48kHz)".into(),
        language_tag: "zh-CN".into(),
        preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
    }];
    let mut patches: Vec<Vec<f32>> = (0..10)
        .map(|p| (0..256).map(|j| ((p * 256 + j) as f32 * 0.005).sin()).collect())
        .collect();
    canonicalize_patches_f16(&mut patches);
    let pcm_48k: Vec<i16> = (0..48_000)
        .map(|i| ((i as f32 * 0.03).sin() * 10000.0) as i16)
        .collect();

    let builtin_anchor = VoiceAnchor {
        meta: StoredVoiceMeta {
            schema_version: ANCHOR_SCHEMA_VERSION,
            origin: AnchorOrigin::Bundled,
            voice_id: "voxcpm_default".into(),
            display_name: "VoxCPM2 默认音色 (48kHz)".into(),
            language_tag: "zh-CN".into(),
            preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
            created_at_ms: 1_700_000_000_123,
            transcript: None,
        },
        sample_rate: 48_000,
        pcm_i16: pcm_48k.clone(),
    };
    save_builtin_anchor_wav_atomic(&dir, &builtin_anchor).expect("persist built-in WAV");
    save_vcache(&cache_dir, &model_fp, &builtin_anchor.content_digest(), 4, 64, &patches);

    let custom_id = "custom_test_voice_01";
    let custom_anchor = VoiceAnchor {
        meta: StoredVoiceMeta {
            schema_version: ANCHOR_SCHEMA_VERSION,
            origin: AnchorOrigin::Cloned,
            voice_id: custom_id.into(),
            display_name: "测试克隆".into(),
            language_tag: "zh-CN".into(),
            preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
            created_at_ms: 1_700_000_000_456,
            transcript: None,
        },
        sample_rate: 48_000,
        pcm_i16: pcm_48k,
    };
    save_anchor_wav_atomic(&dir, &custom_anchor).expect("persist custom WAV");

    let shared = tiny_shared_cache();
    let loaded = load_builtin_anchors_into_cache(
        &dir, &cache_dir, &model_fp, &builtin, &shared, 4, 64, true,
    );
    assert_eq!(loaded, 1);

    let custom_voices = std::sync::RwLock::new(Vec::<StoredVoiceMeta>::new());
    let (key1, snap_opt1) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        "voxcpm_default",
        VoiceAnchorMode::LockedVoice,
        None,
    )
    .expect("built-in snapshot must succeed");
    assert_eq!(key1, "voxcpm_default");
    let (ver1, snap1) = snap_opt1.expect("warm L2 built-in anchor loaded");
    assert!(snap1.prompt_text.is_empty());
    assert_eq!(snap1.prompt_patches, patches);

    // Idempotent reload preserves pre-encoded embeds without bumping version.
    assert!(shared.set_prompt_embeds_if_present("voxcpm_default", ver1, vec![3.5f32; 8]));
    assert_eq!(
        load_builtin_anchors_into_cache(
            &dir, &cache_dir, &model_fp, &builtin, &shared, 4, 64, true,
        ),
        1
    );
    let (ver2, snap2) = snapshot_voice_prompt(
        &builtin,
        &custom_voices,
        &shared,
        "voxcpm_default",
        VoiceAnchorMode::LockedVoice,
        None,
    )
    .unwrap()
    .1
    .unwrap();
    assert_eq!(ver1, ver2);
    assert_eq!(snap2.cached_feat_embeds, Some(vec![3.5f32; 8]));

    // Custom voice enumeration remains strictly isolated from anchors/.
    let customs_disk = load_all_custom_anchor_metas(&dir);
    assert_eq!(customs_disk.len(), 1);
    assert_eq!(customs_disk[0].0.voice_id, custom_id);

    // Wiping L2 cache evicts stale L1 on reload (ready for lazy rebuild) while keeping WAV on disk.
    let _ = std::fs::remove_dir_all(&cache_dir);
    assert_eq!(
        load_builtin_anchors_into_cache(
            &dir, &cache_dir, &model_fp, &builtin, &shared, 4, 64, true,
        ),
        0
    );
    assert!(shared.get_prompt("voxcpm_default").is_none());
    assert!(load_builtin_anchor_wav(&dir, "voxcpm_default").unwrap().is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn canonical_anchor_text_prefers_valid_preview_and_falls_back_cleanly() {
    let rich = VoiceInfo {
        voice_id: "en_default".into(),
        display_name: "English".into(),
        language_tag: "en-US".into(),
        preview_text: "The evening breeze drifted gently across the street.".into(),
    };
    assert_eq!(canonical_anchor_text(&rich), rich.preview_text);

    let short = VoiceInfo {
        voice_id: "voxcpm_default".into(),
        display_name: "Default".into(),
        language_tag: "zh-CN".into(),
        preview_text: "你好".into(),
    };
    assert_eq!(canonical_anchor_text(&short), CANONICAL_BUILTIN_ANCHOR_TEXT);
}

#[test]
fn publish_prompt_inserted_first_writer_wins_and_preserves_version() {
    let shared = tiny_shared_cache();
    let first = VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![1.0f32; 4]],
        cached_feat_embeds: Some(vec![10.0f32; 4]),
        encoder_normalized: false,
    };
    let second = VoxCpmVoicePrompt {
        origin: Default::default(),
        prompt_text: String::new(),
        prompt_patches: vec![vec![2.0f32; 4]],
        cached_feat_embeds: Some(vec![20.0f32; 4]),
        encoder_normalized: false,
    };

    let (v1, p1, inserted1) = shared
        .publish_prompt_inserted("voxcpm_default", first.clone())
        .expect("first publish must succeed");
    assert!(inserted1);
    assert_eq!(p1.prompt_patches, first.prompt_patches);

    let (v2, p2, inserted2) = shared
        .publish_prompt_inserted("voxcpm_default", second)
        .expect("second publish must return winning prompt");
    assert!(!inserted2);
    assert_eq!(v2, v1);
    assert_eq!(p2.prompt_patches, first.prompt_patches);
    assert_eq!(p2.cached_feat_embeds, first.cached_feat_embeds);
}

#[test]
fn builtin_anchor_gate_cancels_waiting_caller_promptly() {
    let gate = Arc::new(BuiltinAnchorGate::new());
    let _held = gate.lock_blocking();

    let cancel = CancelToken::new();
    let cancel_trigger = cancel.clone();
    let gate_waiter = Arc::clone(&gate);
    let waiter = std::thread::spawn(move || gate_waiter.lock_cancellable(&cancel).err());

    std::thread::sleep(std::time::Duration::from_millis(15));
    let t0 = Instant::now();
    cancel_trigger.cancel();
    let err = waiter.join().expect("waiter thread must not panic");
    assert!(matches!(err, Some(TtsError::Cancelled)));
    assert!(
        t0.elapsed() < std::time::Duration::from_millis(200),
        "cancellable gate took too long to unblock: {:?}",
        t0.elapsed()
    );
}

#[test]
fn builtin_anchor_gate_does_not_lose_wakeup_when_cancelled_waiter_races_blocking_waiter() {
    for _ in 0..16 {
        let gate = Arc::new(BuiltinAnchorGate::new());
        let held = gate.lock_blocking();

        let cancel = CancelToken::new();
        let cancel_for_waiter = cancel.clone();
        let gate_cancellable = Arc::clone(&gate);
        let cancellable_waiter = std::thread::spawn(move || {
            gate_cancellable.lock_cancellable(&cancel_for_waiter).err()
        });

        let gate_blocking = Arc::clone(&gate);
        let (done_tx, done_rx) = mpsc::channel();
        let blocking_waiter = std::thread::spawn(move || {
            let _guard = gate_blocking.lock_blocking();
            let _ = done_tx.send(());
        });

        std::thread::sleep(std::time::Duration::from_millis(5));
        // Cancel the cancellable waiter right as the holder releases the gate.
        cancel.cancel();
        drop(held);

        assert!(matches!(
            cancellable_waiter.join().expect("cancellable waiter must not panic"),
            Some(TtsError::Cancelled)
        ));
        assert!(
            done_rx
                .recv_timeout(std::time::Duration::from_millis(500))
                .is_ok(),
            "lock_blocking waiter deadlocked due to lost condvar wakeup"
        );
        blocking_waiter
            .join()
            .expect("blocking waiter must not panic");
    }
}

#[test]
fn voice_design_anchor_persists_wav_and_vcache_and_fails_fast_on_errors() {
    let dir = std::env::temp_dir().join(format!(
        "bellbird_voice_design_wav_{}_{}",
        std::process::id(),
        now_epoch_ms()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp voices dir");
    let cache_dir = dir.join("cache");
    let model_fp = [0x5Au8; 16];

    let shared = tiny_shared_cache();
    let builtin = vec![VoiceInfo {
        voice_id: "voxcpm_default".into(),
        display_name: "Default".into(),
        language_tag: "zh-CN".into(),
        preview_text: CANONICAL_BUILTIN_ANCHOR_TEXT.into(),
    }];
    let voices_dir = std::sync::RwLock::new(Some(dir.clone()));
    let custom_voices = std::sync::RwLock::new(Vec::<StoredVoiceMeta>::new());
    let custom_digests = std::sync::RwLock::new(HashMap::<String, [u8; 16]>::new());
    let custom_voice_lock = std::sync::Mutex::new(());
    let cancel = CancelToken::new();

    let mut expected_patches: Vec<Vec<f32>> = (0..10)
        .map(|p| (0..256).map(|j| ((p * 17 + j) as f32 * 0.01).cos()).collect())
        .collect();
    canonicalize_patches_f16(&mut expected_patches);
    let pcm_48k: Vec<i16> = (0..48_000)
        .map(|i| ((i as f32 * 0.04).sin() * 12000.0) as i16)
        .collect();

    // 1. Fail fast when encoder is absent or not VoxCPM2.
    for (is_v2, has_enc) in [(false, true), (true, false)] {
        assert!(matches!(
            create_voice_from_style_impl(
                is_v2,
                has_enc,
                48_000,
                4,
                64,
                &cache_dir,
                &model_fp,
                &builtin,
                &shared,
                &voices_dir,
                &custom_voices,
                &custom_digests,
                &custom_voice_lock,
                "角色",
                "沉稳男声",
                None,
                &cancel,
                |_, _, _| unreachable!("must fail before synthesis"),
            ),
            Err(TtsError::InvalidModel(_))
        ));
    }

    // 2. Missing dir / empty prompt / cancel / bad patches all fail fast with zero disk files.
    let missing_dir = std::sync::RwLock::new(None);
    assert!(matches!(
        create_voice_from_style_impl(
            true, true, 48_000, 4, 64, &cache_dir, &model_fp, &builtin, &shared,
            &missing_dir, &custom_voices, &custom_digests, &custom_voice_lock,
            "角色", "沉稳男声", None, &cancel,
            |_, _, _| unreachable!(),
        ),
        Err(TtsError::InvalidArgument(_))
    ));
    let pre_cancel = CancelToken::new();
    pre_cancel.cancel();
    assert_eq!(
        create_voice_from_style_impl(
            true, true, 48_000, 4, 64, &cache_dir, &model_fp, &builtin, &shared,
            &voices_dir, &custom_voices, &custom_digests, &custom_voice_lock,
            "角色", "沉稳男声", None, &pre_cancel,
            |_, _, _| unreachable!(),
        )
        .unwrap_err(),
        TtsError::Cancelled
    );
    assert!(load_all_custom_anchor_metas(&dir).is_empty());

    // 3. Valid creation writes canonical 48 kHz WAV + L2 .vcache + L1 prompt.
    let meta = create_voice_from_style_impl(
        true,
        true,
        48_000,
        4,
        64,
        &cache_dir,
        &model_fp,
        &builtin,
        &shared,
        &voices_dir,
        &custom_voices,
        &custom_digests,
        &custom_voice_lock,
        "冷启动角色",
        "沉稳磁性中年男声",
        Some("zh-CN"),
        &cancel,
        |_, _, _| Ok((expected_patches.clone(), pcm_48k.clone(), Some(vec![0.5; 8]), true)),
    )
    .expect("voice design anchor save ok");

    assert!(is_valid_custom_voice_id(&meta.voice_id));
    assert!(dir.join(format!("{}.wav", meta.voice_id)).is_file());
    assert!(meta.transcript.as_ref().is_some_and(|t| t.confirmed));

    // 4. Fresh process reload hits L2 .vcache into L1 directly.
    let fresh_shared = tiny_shared_cache();
    let fresh_customs = std::sync::RwLock::new(Vec::<StoredVoiceMeta>::new());
    let fresh_digests = std::sync::RwLock::new(HashMap::<String, [u8; 16]>::new());
    assert_eq!(
        load_custom_voices_into_cache(
            &dir,
            &cache_dir,
            &model_fp,
            &builtin,
            &fresh_shared,
            &fresh_customs,
            &fresh_digests,
            4,
            64,
        ),
        1
    );
    assert_eq!(
        fresh_shared.get_prompt(&meta.voice_id).unwrap().prompt_patches,
        expected_patches
    );

    // 5. After wiping L2 cache, WAV anchor remains intact & indexed for lazy rebuild.
    let _ = std::fs::remove_dir_all(&cache_dir);
    let cold_shared = tiny_shared_cache();
    let cold_customs = std::sync::RwLock::new(Vec::<StoredVoiceMeta>::new());
    let cold_digests = std::sync::RwLock::new(HashMap::<String, [u8; 16]>::new());
    assert_eq!(
        load_custom_voices_into_cache(
            &dir,
            &cache_dir,
            &model_fp,
            &builtin,
            &cold_shared,
            &cold_customs,
            &cold_digests,
            4,
            64,
        ),
        1
    );
    assert!(cold_shared.get_prompt(&meta.voice_id).is_none());
    assert!(cold_digests.read().unwrap().contains_key(&meta.voice_id));
    assert_eq!(load_custom_anchor_wav(&dir, &meta.voice_id).unwrap().pcm_i16, pcm_48k);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn voxcpm_model_factory_arch_matching_and_parked_recovery_fail_fast() {
    use super::VoxCpmModelFactory;
    use voice_runtime::ModelFactory;

    let factory = VoxCpmModelFactory::contract();
    assert!(factory.supports_arch("voxcpm15"));
    assert!(factory.supports_arch("voxcpm2"));
    assert!(!factory.supports_arch("prosody_lm"));
    assert!(!factory.supports_arch("mock"));

    let parked_slot = std::sync::RwLock::new(None);
    let shared = Arc::new(tiny_shared_cache());
    let profile = DeviceProfile::probe();
    let npu_reinit_attempts = std::sync::atomic::AtomicUsize::new(0);
    let err = recover_prepared_resident(
        &parked_slot,
        false,
        Path::new("."),
        &AccelOffloadConfig::default(),
        None,
        &npu_reinit_attempts,
        &profile,
        &shared,
        VocoderPrecision::Fp16,
    );
    assert!(matches!(err, Err(TtsError::Internal(_))));
}

#[test]
fn park_guard_fails_fast_when_extra_worker_arc_clone_is_live() {
    use super::take_resident_if_idle;
    use std::sync::atomic::{AtomicU8, Ordering};
    use voice_runtime::ResidencyState;

    let slot = std::sync::RwLock::new(Some(Arc::new(42u32)));
    let residency = AtomicU8::new(ResidencyState::Active as u8);
    let worker_clone = Arc::clone(slot.read().unwrap().as_ref().unwrap());

    // Extra worker clone is alive -> park must fail fast without touching slot or residency.
    let err = take_resident_if_idle(&slot, &residency).unwrap_err();
    assert!(matches!(err, TtsError::Internal(_)));
    assert!(slot.read().unwrap().is_some());
    assert_eq!(residency.load(Ordering::Acquire), ResidencyState::Active as u8);

    // Once the unwinding worker drops its Arc clone, park succeeds cleanly.
    drop(worker_clone);
    let taken = take_resident_if_idle(&slot, &residency).unwrap();
    assert_eq!(taken.as_deref(), Some(&42u32));
    assert!(slot.read().unwrap().is_none());
    assert_eq!(residency.load(Ordering::Acquire), ResidencyState::Parked as u8);
}


#[test]
fn select_htp_vocoder_cores_prefers_two_free_perf_cores_and_shrinks_when_severe() {
    use super::select_htp_vocoder_cores;
    use voice_hal::{ClusterKind, CpuCluster, IsaFeatures, IsaTier, NpuCapability};

    let make_profile = |perf_cores: Vec<usize>, prime_cores: Vec<usize>| {
        let mut clusters = vec![CpuCluster {
            kind: ClusterKind::Prime,
            max_freq_khz: 5_011_200,
            l2_cache_kb: 0,
            core_ids: prime_cores,
        }];
        if !perf_cores.is_empty() {
            clusters.push(CpuCluster {
                kind: ClusterKind::Perf,
                max_freq_khz: 4_032_000,
                l2_cache_kb: 0,
                core_ids: perf_cores,
            });
        }
        DeviceProfile {
            arch: "aarch64",
            isa_tier: IsaTier::ArmI8mm,
            isa_features: IsaFeatures::default(),
            logical_cores: clusters.iter().map(|c| c.core_ids.len()).sum(),
            clusters,
            recommended_batch_size: 4,
            npu: NpuCapability::default(),
        }
    };

    // Xiaomi 18-like: 6 Perf cores [3,4,5,0,1,2] + 2 Prime cores [6,7].
    let x18 = make_profile(vec![3, 4, 5, 0, 1, 2], vec![6, 7]);
    assert_eq!(select_htp_vocoder_cores(&x18, 1, ThermalLevel::None), vec![4, 5]);
    assert_eq!(select_htp_vocoder_cores(&x18, 1, ThermalLevel::Light), vec![4, 5]);
    assert_eq!(select_htp_vocoder_cores(&x18, 1, ThermalLevel::Moderate), vec![4, 5]);
    assert_eq!(select_htp_vocoder_cores(&x18, 1, ThermalLevel::Severe), vec![4]);
    assert_eq!(select_htp_vocoder_cores(&x18, 1, ThermalLevel::Critical), vec![4]);

    // Only 1 free Perf core after AR pool -> returns just that 1 core.
    assert_eq!(select_htp_vocoder_cores(&x18, 5, ThermalLevel::None), vec![2]);
    // AR pool consumed all Perf cores -> falls back to first Perf core.
    assert_eq!(select_htp_vocoder_cores(&x18, 6, ThermalLevel::None), vec![3]);
}

#[test]
fn prefill_perf_hint_defaults_none_and_overrides_when_set() {
    let default_cfg = VoxCpmGenerateConfig::default();
    assert_eq!(default_cfg.prefill_perf_hint, None);
    assert_eq!(default_cfg.prefill_perf_hint.unwrap_or(default_cfg.perf_hint), default_cfg.perf_hint);

    let custom_cfg = VoxCpmGenerateConfig {
        perf_hint: PerfHint::Balanced,
        prefill_perf_hint: Some(PerfHint::Sustained),
        ..Default::default()
    };
    assert_eq!(custom_cfg.prefill_perf_hint.unwrap_or(custom_cfg.perf_hint), PerfHint::Sustained);
}


#[test]
fn select_stream_perf_hint_keeps_balanced_at_1x_and_steps_up_for_fast_rate_when_cool() {
    use super::select_stream_perf_hint;

    // Normal rate stays Balanced when cool.
    assert_eq!(select_stream_perf_hint(true, PerfHint::Balanced, 1.0, ThermalLevel::None), PerfHint::Balanced);
    assert_eq!(select_stream_perf_hint(true, PerfHint::Balanced, 1.15, ThermalLevel::Light), PerfHint::Balanced);

    // Fast rate steps Balanced -> Sustained only while cool (< Moderate).
    assert_eq!(select_stream_perf_hint(true, PerfHint::Balanced, 1.2, ThermalLevel::None), PerfHint::Sustained);
    assert_eq!(select_stream_perf_hint(true, PerfHint::Balanced, 1.5, ThermalLevel::Light), PerfHint::Sustained);

    // Under heat (>= Moderate), always yields to thermal policy.
    for lvl in [ThermalLevel::Moderate, ThermalLevel::Severe, ThermalLevel::Critical] {
        assert_eq!(select_stream_perf_hint(true, PerfHint::Balanced, 1.5, lvl), PerfHint::from_thermal(lvl));
    }

    // Non-HTP path always uses thermal policy.
    assert_eq!(select_stream_perf_hint(false, PerfHint::Balanced, 1.5, ThermalLevel::None), PerfHint::from_thermal(ThermalLevel::None));

    // Explicit Eco stays Eco even at 1.5x.
    assert_eq!(select_stream_perf_hint(true, PerfHint::Eco, 1.5, ThermalLevel::None), PerfHint::Eco);
}
