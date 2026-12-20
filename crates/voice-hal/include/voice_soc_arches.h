/* AUTO-GENERATED from crates/voice-hal/soc_registry.toml. DO NOT EDIT BY HAND.
 * Regenerate with: python3 scripts/gen_soc_arches_header.py --write
 * Verify sync with: python3 scripts/gen_soc_arches_header.py --check
 */
#ifndef VOICE_SOC_ARCHES_H
#define VOICE_SOC_ARCHES_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define VOICE_SOC_REGISTRY_SCHEMA_VERSION 1u
#define VOICE_QNN_KNOWN_ARCH_COUNT 6u

static inline bool voice_qnn_is_known_hexagon_arch(uint16_t arch) {
    switch (arch) {
        case 69u:
        case 73u:
        case 75u:
        case 79u:
        case 81u:
        case 85u:
            return true;
        default:
            return false;
    }
}

static inline bool voice_qnn_arch_supports_native_w4a16(uint16_t arch) {
    switch (arch) {
        case 73u:
        case 75u:
        case 79u:
        case 81u:
        case 85u:
            return true;
        default:
            return false;
    }
}

#ifdef __cplusplus
}
#endif

#endif /* VOICE_SOC_ARCHES_H */
