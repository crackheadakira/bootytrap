#ifndef BOOTYTRAP_XMA2_DECODER_H
#define BOOTYTRAP_XMA2_DECODER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BOOTYTRAP_XMA2_PACKET_BYTES 2048u

typedef struct BootytrapXma2Decoder BootytrapXma2Decoder;
typedef struct BootytrapXma2PcmBlock BootytrapXma2PcmBlock;

enum BootytrapXma2Status {
  BOOTYTRAP_XMA2_OK = 0,
  BOOTYTRAP_XMA2_INVALID_ARGUMENT = 1,
  BOOTYTRAP_XMA2_INVALID_FORMAT = 2,
  BOOTYTRAP_XMA2_BAD_PACKET_SIZE = 3,
  BOOTYTRAP_XMA2_OUT_OF_MEMORY = 4,
  BOOTYTRAP_XMA2_DECODER_FAILURE = 5,
  BOOTYTRAP_XMA2_PANIC = 6,
};

int32_t bootytrap_xma2_decoder_create(uint32_t sample_rate, uint32_t channels,
                                    BootytrapXma2Decoder **out_decoder);
int32_t bootytrap_xma2_decode_buffer(BootytrapXma2Decoder *decoder,
                                   const uint8_t *input, size_t input_len,
                                   BootytrapXma2PcmBlock **out_block);
void bootytrap_xma2_decoder_destroy(BootytrapXma2Decoder *decoder);
const int16_t *bootytrap_xma2_pcm_data(const BootytrapXma2PcmBlock *block);
size_t bootytrap_xma2_pcm_sample_count(const BootytrapXma2PcmBlock *block);
void bootytrap_xma2_pcm_destroy(BootytrapXma2PcmBlock *block);

#ifdef __cplusplus
}
#endif

#endif
