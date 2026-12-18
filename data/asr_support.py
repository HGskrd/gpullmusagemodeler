"""ASR profiles and published word-error-rate evidence."""

from dataclasses import replace

from .model_class import RealtimeProfile, TransducerProfile
from .release_quality_202610 import RELEASE_ASR_WER_ROWS

RWKV7_G1_HEAD_DIM = 64
RWKV7_G1_CONTEXT = 8192
RWKV7_G1_BASE_CAPABILITIES = frozenset({"reasoning"})
RWKV7_G1_TOOL_CAPABILITIES = frozenset({"tools", "reasoning"})
# 2026-12-18 audit. Tensor splits use the pinned safetensors headers referenced
# by models_asr.CHECKPOINTS. Rates and histories below are planning assumptions
# unless explicitly described as published. Work is per audio stream.
VOXTRAL_REALTIME_PROFILE = RealtimeProfile(
    label="Realtime ASR",
    tokens_per_second=12.5,
    audio_ms_per_token=80.0,
    target_delay_ms=480,
    state_tokens=8192,
    source="mistralai/Voxtral-Mini-4B-Realtime-2602",
    note="Each 80 ms tick runs four causal encoder frames and one projected decoder step "
    "including padding. Reserve full 750-frame encoder and 8,192-position decoder windows. "
    "The 480 ms delay represents six ticks. Incremental cache reuse requires runtime validation.",
    audio_chunk_seconds=0.08,
    audio_frame_rate=50,
    audio_encoder_params=970_395_392,
    audio_tokens_per_step=4,
    audio_attention_layers=32,
    audio_attention_heads=32,
    audio_attention_head_dim=64,
    audio_attention_window=750,
    encoder_cache_frames=750,
    decoder_window=8192,
    decoder_params=3_434_118_144 + 25_165_824,
)
MIMO_V25_ASR_PROFILE = RealtimeProfile(
    label="Offline ASR · Xiaomi loader",
    tokens_per_second=6.25,
    audio_ms_per_token=160.0,
    target_delay_ms=1600,
    state_tokens=8192,
    source="XiaomiMiMo/MiMo-V2.5-ASR + XiaomiMiMo/MiMo-Audio-Tokenizer",
    note="Xiaomi loads the model and a separate 2.592 GB BF16 audio tokenizer on one GPU. "
    "The tokenizer stays BF16 in conversion estimates. Its preprocessing time and workspace "
    "are unmeasured. Use 1.6 s of audio at 25 Hz, four frames per group, 6.25 transcript "
    "tokens/s and a full 8k decoder window as an offline workload proxy. Streaming is unverified.",
    # XiaomiMiMo/MiMo-Audio-Tokenizer@37314e0b198c9c4a4ada6df3ea8c835d23c1d43c
    # Hub F32 + BF16 counts, reviewed 2026-12-18. See .bfloat16().to(self.device)
    # https://github.com/XiaomiMiMo/MiMo-V2.5-ASR/blob/f3f4c0926a4ddfb3a6206c53c6fdb2ba47753bdf/src/mimo_audio/mimo_audio.py#L79-L120
    tokenizer_resident_bytes=2 * (657_471_254 + 638_328_320),
    single_device=True,
    streaming=False,
    audio_chunk_seconds=1.6,
    audio_frame_rate=25,
    audio_embedding_rate=6.25,
    audio_encoder_params=100_695_040 + 16_777_216,
    audio_encoder_stages=((100_695_040, 25, 6), (16_777_216, 6.25, 0)),
    audio_attention_layers=6,
    audio_attention_heads=64,
    audio_attention_head_dim=16,
    audio_attention_window=4,
    decoder_params=7_622_619_136,
    decoder_window=8192,
)
VIBEVOICE_ASR_STREAMING_SOURCES_CAPTURED_AT = "2026-09-07"
VIBEVOICE_ASR_STREAMING_SOURCES = (
    "https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-1.5B",
    "https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-1.5B/blob/4262d23d8a539a6530cf64fbd0b1751ef9a30853/config.json",
    "https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-1.5B/blob/4262d23d8a539a6530cf64fbd0b1751ef9a30853/preprocessor_config.json",
    "https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-7B",
    "https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-7B/blob/60d858b518b4e19d404af3737f848fc185b30177/config.json",
    "https://huggingface.co/microsoft/VibeVoice-ASR-Streaming-7B/blob/60d858b518b4e19d404af3737f848fc185b30177/preprocessor_config.json",
    "https://arxiv.org/abs/2609.02812",
)
VIBEVOICE_ASR_STREAMING_PROFILE = RealtimeProfile(
    label="Multilingual Streaming Speaker-attributed ASR",
    tokens_per_second=7.5,
    audio_ms_per_token=1000.0 / 7.5,
    target_delay_ms=2000,
    state_tokens=8192,
    source="microsoft/VibeVoice-ASR-Streaming-1.5B / -7B + arXiv:2609.02812",
    note="22 new frames plus four lookahead frames per update. Approximate the dual causal "
    "convolution tokenizers and connectors at their 7.5 Hz latent rate. Assume 7.5 generated "
    "tokens/s including speaker metadata, 8,192 retained positions and a 2 s compute deadline. "
    "Validate against Microsoft's 7B BF16 vLLM RTF of 0.073-0.104 on one A100 80GB PCIe.",
    audio_chunk_seconds=22 / 7.5,
    audio_frame_rate=7.5,
    audio_embedding_rate=7.5,
    lookahead_frames=4,
    audio_encoder_params=1_037_028_321,
    decoder_params=1_777_088_000,
    decoder_window=8192,
)
VIBEVOICE_ASR_STREAMING_7B_PROFILE = replace(
    VIBEVOICE_ASR_STREAMING_PROFILE,
    audio_encoder_params=1_058_405_345,
    decoder_params=7_615_616_512,
)
GEMMA_4_E2B_ASR_PROFILE = RealtimeProfile(
    label="Offline Multilingual ASR",
    tokens_per_second=6,
    audio_ms_per_token=40.0,
    target_delay_ms=30000,
    state_tokens=750,
    source="google/gemma-4-E2B-it + Gemma 4 Technical Report",
    note="30 s of audio gives 750 embeddings at 25 Hz. Charge the 305M Conformer at the "
    "downsampled rate, then prefill and assume six generated tokens/s. Decoder active counts "
    "and frontend timing are uncalibrated proxies.",
    audio_chunk_seconds=30,
    audio_frame_rate=25,
    audio_embedding_rate=25,
    audio_encoder_params=305e6,
    audio_attention_layers=12,
    audio_attention_heads=8,
    audio_attention_head_dim=128,
    audio_attention_window=13,
    decoder_params=2_298_639_651,
    streaming=False,
)
GEMMA_4_E4B_ASR_PROFILE = replace(
    GEMMA_4_E2B_ASR_PROFILE,
    source="google/gemma-4-E4B-it + Gemma 4 Technical Report",
    decoder_params=4_699_496_746,
)
GEMMA_4_12B_ASR_PROFILE = RealtimeProfile(
    label="Offline Multilingual ASR",
    tokens_per_second=6,
    audio_ms_per_token=40.0,
    target_delay_ms=30000,
    state_tokens=750,
    source="google/gemma-4-12B-it + Gemma 4 Technical Report",
    note="30 s of 16 kHz audio yields 750 directly projected vectors with no separate audio encoder. "
    "Assume six generated tokens/s. Decoder work includes the projection as a proxy.",
    audio_chunk_seconds=30,
    audio_embedding_rate=25,
    decoder_params=11_959_730_224,
    streaming=False,
)
INKLING_ASR_SOURCES_CAPTURED_AT = "2026-08-23"
INKLING_ASR_SOURCES = (
    "https://huggingface.co/thinkingmachines/Inkling",
    "https://huggingface.co/thinkingmachines/Inkling-Small",
    "https://huggingface.co/thinkingmachines/Inkling-NVFP4/blob/main/processor_config.json",
    "https://huggingface.co/thinkingmachines/Inkling-Small/blob/main/processor_config.json",
)
INKLING_ASR_PROFILE = RealtimeProfile(
    label="Offline Multilingual ASR",
    tokens_per_second=6,
    audio_ms_per_token=50.0,
    target_delay_ms=1_200_000,
    state_tokens=24_000,
    source="thinkingmachines/Inkling + processor_config.json",
    note="Prefill the 20 Hz dMel prefix at the recommended clip limit. Assume equally likely "
    "4, 6 and 8 transcript tokens/s, reserving memory for the longest. Published active "
    "parameters and independent uniform expert routing are proxies. No native streaming assumed.",
    streaming=False,
    audio_chunk_seconds=1200,
    audio_embedding_rate=20,
    decoder_params=41e9,
    transcript_rates=(4, 6, 8),
)
INKLING_SMALL_ASR_PROFILE = replace(
    INKLING_ASR_PROFILE,
    target_delay_ms=120_000,
    state_tokens=2_400,
    source="thinkingmachines/Inkling-Small + processor_config.json",
    audio_chunk_seconds=120,
    decoder_params=12e9,
)


def _fastconformer(
    source: str,
    chunk_ms: int,
    left: int,
    encoder: int,
    joint: int,
    vocabulary: int,
    *,
    label: str = "Streaming ASR",
    small: bool = False,
    note: str = "",
    reference: int = 0,
) -> RealtimeProfile:
    # Header-derived LSTM and projection sizes for the 640-wide predictor.
    # Transfer the layout to the three card-only variants at their own scale.
    return RealtimeProfile(
        label=label,
        tokens_per_second=6,
        audio_ms_per_token=80,
        target_delay_ms=chunk_ms,
        state_tokens=left,
        source=source,
        note=note + " Charge 80 ms FastConformer frames, encoder cache, eight frames of "
        "convolution history per streaming layer, predictor state and joint logits. Assume "
        "six emitted symbols/s and one blank per frame. Batching and kernels need calibration.",
        audio_chunk_seconds=chunk_ms / 1000,
        audio_frame_rate=12.5,
        audio_encoder_params=encoder,
        audio_attention_layers=17 if small else 24,
        audio_attention_heads=8,
        audio_attention_head_dim=64 if small else 128,
        encoder_cache_frames=left,
        encoder_conv_frames=8 if left else 0,
        transducer=TransducerProfile(
            1_744_000 if small else 6_974_080, joint, 320 if small else 640, 2, vocabulary
        ),
        streaming=bool(left),
        h100_reference_streams=reference,
    )


NEMOTRON_SPEECH_STREAMING_PROFILE = _fastconformer(
    "nvidia/nemotron-speech-streaming-en-0.6b",
    560,
    70,
    609_797_760,
    657_025,
    1025,
)
NEMOTRON_35_ASR_STREAMING_PROFILE = _fastconformer(
    "nvidia/nemotron-3.5-asr-streaming-0.6b",
    560,
    56,
    614_257_280,
    8_389_408,
    13088,
    label="Multilingual Streaming ASR",
    reference=1500,
    note="NVIDIA reports 1,500 streams per H100 at 560 ms. Use that point as a conservative "
    "ceiling only for one H100 per BF16 replica. Precision and runtime settings are incomplete. "
    "Reference checked 2026-12-18 at https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/"
    "resolve/ea30d66debe3740a08b573244286791d423d6b3e/throughput_vs_chunk.png",
)
PARAKEET_UNIFIED_STREAMING_PROFILE = _fastconformer(
    "nvidia/parakeet-unified-en-0.6b",
    560,
    70,
    590_000_000,
    657_025,
    1025,
    note="5.6 s left context. Convolution and transducer geometry use a Nemotron proxy.",
)
PARAKEET_REALTIME_EOU_PROFILE = _fastconformer(
    "nvidia/parakeet_realtime_eou_120m-v1",
    160,
    70,
    117_000_000,
    329_025,
    1025,
    label="Streaming ASR + EOU",
    small=True,
    note="160 ms updates. Convolution and predictor sizes use a scaled Nemotron proxy.",
)
MULTITALKER_PARAKEET_STREAMING_PROFILE = _fastconformer(
    "nvidia/multitalker-parakeet-streaming-0.6b-v1",
    1120,
    70,
    590_000_000,
    657_025,
    1025,
    label="Streaming Multitalker ASR",
    note="One stream per active speaker. Convolution and transducer geometry use a Nemotron proxy.",
)
PARAKEET_TDT_06B_V3_PROFILE = _fastconformer(
    "nvidia/parakeet-tdt-0.6b-v3",
    30000,
    0,
    609_584_792,
    5_254_918,
    8198,
    label="Offline ASR",
    note="30 s TDT clip with full encoder attention. No duration skipping credited.",
)

# Mimi is a separate file in both repositories. Only the audio input path is
# active. Quantizer work is a full-table scan proxy per 12.5 Hz frame.
KYUTAI_STT_1B_PROFILE = RealtimeProfile(
    label="Streaming ASR",
    tokens_per_second=12.5,
    audio_ms_per_token=80.0,
    target_delay_ms=500,
    state_tokens=750,
    source="kyutai/stt-1b-en_fr",
    note="Each 80 ms Mimi frame supplies 32 codebook lookups to one shared trunk step "
    "with one text output including padding. Assume 25 Hz encoder and 12.5 Hz quantizer "
    "work. Mimi convolution, cache size and codebook kernels remain uncalibrated proxies.",
    audio_chunk_seconds=0.08,
    audio_frame_rate=25,
    audio_encoder_stages=((38_867_232, 25, 8), (17_367_072, 12.5, 0)),
    audio_encoder_params=56_234_304,
    audio_attention_layers=8,
    audio_attention_heads=8,
    audio_attention_head_dim=64,
    encoder_cache_frames=250,
    audio_codebooks=32,
    decoder_window=750,
    decoder_params=989_204_480 - 32 * 2048 * 2048,
)
KYUTAI_STT_2_6B_PROFILE = replace(
    KYUTAI_STT_1B_PROFILE,
    target_delay_ms=2500,
    state_tokens=375,
    source="kyutai/stt-2.6b-en",
    decoder_window=375,
    decoder_params=2_617_118_720 - 32 * 2048 * 2048,
)


def _moonshine(
    size: str, layers: int, heads: int, dim: int, frontend: int, encoder: int, decoder: int
) -> RealtimeProfile:
    return RealtimeProfile(
        label="Streaming ASR",
        tokens_per_second=12.5,
        audio_ms_per_token=20,
        target_delay_ms=80,
        state_tokens=375,
        source=f"UsefulSensors/moonshine-streaming-{size}",
        note="5 ms input frames, stride four and 16-frame encoder history with up to four "
        "lookahead frames. Assume one generated token per 80 ms update and a 30 s session "
        "for independent decoder and cross-attention caches. The frontend is charged at "
        "the full 200 Hz input rate. Update cadence and replay require calibration.",
        audio_chunk_seconds=0.08,
        audio_frame_rate=50,
        audio_encoder_params=frontend + encoder,
        audio_encoder_stages=((frontend, 200, 0), (encoder, 50, layers)),
        audio_attention_layers=layers,
        audio_attention_heads=heads,
        audio_attention_head_dim=dim,
        encoder_cache_frames=16,
        lookahead_frames=4,
        cross_attention=True,
        cross_cache_frames=1500,
        decoder_window=375,
        decoder_params=decoder,
    )


MOONSHINE_STREAMING_TINY_PROFILE = _moonshine("tiny", 6, 8, 40, 2_074_561, 7_386_560, 34_593_600)
MOONSHINE_STREAMING_SMALL_PROFILE = _moonshine(
    "small", 10, 8, 64, 7_739_461, 43_493_620, 88_902_144
)
MOONSHINE_STREAMING_MEDIUM_PROFILE = _moonshine(
    "medium", 14, 10, 64, 11_860_225, 93_661_440, 160_376_448
)
FUN_ASR_NANO_PROFILE = RealtimeProfile(
    label="Realtime ASR",
    tokens_per_second=6.25,
    audio_ms_per_token=160.0,
    target_delay_ms=160,
    state_tokens=8192,
    source="FunAudioLLM/Fun-ASR-Nano-2512",
    note="Uncalibrated proxy for the 50-block SenseVoice encoder and adapter. Assume 200M "
    "encoder parameters at 25 Hz, 6.25 audio embeddings/s and one transcript token per "
    "160 ms update. Assume 8k decoder history and a 25-frame encoder cache.",
    audio_chunk_seconds=0.16,
    audio_frame_rate=25,
    audio_embedding_rate=6.25,
    audio_encoder_params=200e6,
    audio_attention_layers=50,
    audio_attention_heads=8,
    audio_attention_head_dim=64,
    encoder_cache_frames=25,
    decoder_window=8192,
    decoder_params=600e6,
)
GRANITE_4_1B_SPEECH_PROFILE = RealtimeProfile(
    label="Offline ASR",
    tokens_per_second=6,
    audio_ms_per_token=100,
    target_delay_ms=30000,
    state_tokens=4096,
    source="ibm-granite/granite-4.0-1b-speech",
    note="30 s clip, 50 Hz stacked features, fivefold downsampling to 10 Hz projector "
    "queries and an assumed six transcript tokens/s. The 4,096-position text limit "
    "covers prefix and transcript together. Q-Former timing is approximate.",
    streaming=False,
    audio_chunk_seconds=30,
    audio_frame_rate=50,
    audio_embedding_rate=10,
    audio_encoder_params=475_931_996,
    audio_encoder_stages=((440_234_332, 50, 16), (35_697_664, 10, 0)),
    audio_attention_layers=16,
    audio_attention_heads=8,
    audio_attention_head_dim=128,
    audio_attention_window=200,
    decoder_params=1_837_275_136,
)
COHERE_TRANSCRIBE_PROFILE = RealtimeProfile(
    label="Offline Multilingual ASR · uncalibrated proxy",
    tokens_per_second=5,
    audio_ms_per_token=80,
    target_delay_ms=30000,
    state_tokens=150,
    source="CohereLabs/cohere-transcribe-03-2026",
    note="Gated config. Only the card and BF16 tensor count are confirmed. Transfer "
    "Cohere 2.0 Conformer and cross-attention geometry as a proxy with 12.5 encoder "
    "frames/s and five generated tokens/s over a 30 s clip. No measured runtime.",
    streaming=False,
    audio_chunk_seconds=30,
    audio_frame_rate=12.5,
    audio_encoder_params=1_913_468_688,
    audio_attention_layers=48,
    audio_attention_heads=8,
    audio_attention_head_dim=160,
    decoder_params=152_335_360,
    cross_attention=True,
)


# ---------------------------------------------------------------------------
# Published ASR quality: word error rate (WER) by benchmark/language, in
# percent; lower is better. Used by the "ASR Quality" plot (max streams vs
# WER). Capacity is benchmark-independent in this closed-form model, so each
# benchmark point for a model sits at the same max-stream height.
#
# Sources:
# - https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602
#   FLEURS row for 480 ms streaming WER.
# - https://mimo.xiaomi.com/mimo-v2-5-asr
#   Xiaomi-published Open ASR English average. MiMo is documented as
#   Chinese-English; no primary French WER was found.
# - https://artificialanalysis.ai/speech-to-text/batch#error-rate
#   AA-WER v2 is an English batch score over AA-AgentTalk, VoxPopuli-Cleaned-AA,
#   and Earnings22-Cleaned-AA. The closest source-backed French public rows
#   used here are CoVoST for short-form prompted speech, FLEURS for formal
#   read-speech, and MLS for long-form speech. VoxPopuli-fr would be the closest
#   French parliamentary match, but the current public model table used below
#   does not publish matching rows for this catalog's models.
# - NVIDIA, Kyutai, Moonshine, IBM, and Hugging Face model cards / Open ASR
#   leaderboard rows for the added open/self-hosted ASR models below.
# - https://huggingface.co/datasets/Steveeeeeeen/multilingual_evals
#   Hugging Face Open ASR multilingual CSV for French CoVoST/MLS/FLEURS rows
#   where the catalog model has a current public result.
# - https://arxiv.org/abs/2603.11243
#   IBM Granite 4.0 Speech paper, CommonVoice French full-AR WER.
# - https://arxiv.org/abs/2607.02770
#   Google Gemma 4 Technical Report, Tables 7-8, FLEURS English and French WER.
# French rows are filled only when a source-backed French WER was found; models
# that are English-only or have no published French table intentionally omit the
# French benchmark keys unless the whole model is marked placeholder.
# ---------------------------------------------------------------------------
ASR_WER_LANGUAGES: tuple[str, ...] = (
    "en",
    "en_ami_ihm",
    "fr_mlc",
    "fr_covost",
    "fr_fleurs",
    "fr_mls",
    "fr_commonvoice",
)
ASR_WER_LANGUAGE_LABELS: dict[str, str] = {
    "en": "English",
    "en_ami_ihm": "English AMI-IHM",
    # Legacy aggregate label kept for imports/tests; not included in
    # ASR_WER_LANGUAGES because the chart now plots the component French rows.
    "fr": "French aggregate",
    "fr_mlc": "French MLC-Challenge",
    "fr_covost": "French CoVoST",
    "fr_fleurs": "French FLEURS",
    "fr_mls": "French MLS",
    "fr_commonvoice": "French Common Voice",
}
ASR_WER_LANGUAGE_SOURCES: dict[str, dict[str, str]] = {
    "voxtral-realtime-mini-4b": {
        "en": "Mistral FLEURS benchmark, 480 ms streaming delay, English WER.",
        "fr": "Legacy aggregate mean over French CoVoST, FLEURS, and MLS rows.",
        "fr_covost": "Hugging Face Open ASR multilingual eval, French CoVoST row; closest current source-backed proxy for AA-AgentTalk-style short prompted speech.",
        "fr_fleurs": "Hugging Face Open ASR multilingual eval, French FLEURS row; closest current source-backed French formal/read-speech proxy.",
        "fr_mls": "Hugging Face Open ASR multilingual eval, French MLS row; closest current source-backed long-form French proxy.",
    },
    "mimo-v2.5-asr": {
        "en": "Xiaomi MiMo General English Recognition Open ASR average WER.",
    },
    "microsoft-vibevoice-asr-streaming-1.5b": {
        "en_ami_ihm": "Microsoft VibeVoice-ASR-Streaming Technical Report Table 5, AMI-IHM English WER for the released 1.5B 22-frame streaming configuration.",
    },
    "microsoft-vibevoice-asr-streaming-7b": {
        "en": "Microsoft VibeVoice-ASR-Streaming Technical Report Table 1, MLC-Challenge English WER for the released 7B 22-frame streaming configuration.",
        "en_ami_ihm": "Microsoft VibeVoice-ASR-Streaming Technical Report Table 5, AMI-IHM English WER for the released 7B 22-frame streaming configuration.",
        "fr_mlc": "Microsoft VibeVoice-ASR-Streaming Technical Report Table 1, MLC-Challenge French WER for the released 7B 22-frame streaming configuration.",
    },
    "gemma-4-e2b-asr": {
        "en": "Google Gemma 4 Technical Report Table 7, FLEURS English WER.",
        "fr_fleurs": "Google Gemma 4 Technical Report Table 7, FLEURS French WER.",
    },
    "gemma-4-e4b-asr": {
        "en": "Google Gemma 4 Technical Report Table 7, FLEURS English WER.",
        "fr_fleurs": "Google Gemma 4 Technical Report Table 7, FLEURS French WER.",
    },
    "gemma-4-12b-unified-asr": {
        "en": "Google Gemma 4 Technical Report Table 8, FLEURS English WER.",
        "fr_fleurs": "Google Gemma 4 Technical Report Table 8, FLEURS French WER.",
    },
    "nvidia-nemotron-speech-streaming-0.6b": {
        "en": "NVIDIA comparison table, HuggingFace OpenASR average WER at 0.56 s streaming latency.",
    },
    "nvidia-nemotron-3.5-asr-streaming-0.6b": {
        "en": "NVIDIA Nemotron 3.5 ASR model card, FLEURS English WER at 560 ms LangID streaming chunk.",
        "fr_fleurs": "NVIDIA Nemotron 3.5 ASR model card, FLEURS French WER at 560 ms LangID streaming chunk.",
    },
    "nvidia-parakeet-unified-0.6b": {
        "en": "NVIDIA comparison table, HuggingFace OpenASR average WER at 0.56 s streaming latency.",
    },
    "nvidia-parakeet-realtime-eou-120m": {
        "en": "NVIDIA model card, HuggingFace OpenASR average WER at 160 ms streaming setting.",
    },
    "nvidia-multitalker-parakeet-streaming-0.6b": {
        "en": "NVIDIA model card, single-speaker-mode HuggingFace OpenASR average WER.",
    },
    "kyutai-stt-1b-en-fr": {
        "en": "Placeholder: Kyutai publishes model latency and throughput, but no text WER table was found.",
        "fr": "Placeholder legacy aggregate: Kyutai publishes model latency and throughput, but no text WER table was found.",
        "fr_covost": "Placeholder French CoVoST proxy: Kyutai publishes model latency and throughput, but no text WER table was found.",
    },
    "kyutai-stt-2.6b-en": {
        "en": "Kyutai Hugging Face evaluation, HuggingFace OpenASR mean WER.",
    },
    "moonshine-streaming-tiny": {
        "en": "Useful Sensors Moonshine Streaming model card, Open ASR average WER.",
    },
    "moonshine-streaming-small": {
        "en": "Useful Sensors Moonshine Streaming model card, Open ASR average WER.",
    },
    "moonshine-streaming-medium": {
        "en": "Useful Sensors Moonshine Streaming model card, Open ASR average WER.",
    },
    "fun-asr-nano-2512": {
        "en": "Placeholder: FunAudioLLM publishes realtime capability and parameter count, but no comparable OpenASR WER was found.",
    },
    "granite-4.0-1b-speech": {
        "en": "IBM Granite model card, HuggingFace OpenASR average WER.",
        "fr": "Legacy aggregate alias for IBM Granite 4.0 Speech paper, CommonVoice French full-AR WER.",
        "fr_commonvoice": "IBM Granite 4.0 Speech paper, CommonVoice French full-AR WER.",
    },
    "nvidia-parakeet-tdt-0.6b-v3": {
        "en": "NVIDIA model card, HuggingFace OpenASR average WER.",
        "fr": "Legacy aggregate mean over French CoVoST, FLEURS, and MLS rows.",
        "fr_covost": "Hugging Face Open ASR multilingual eval, French CoVoST row; closest current source-backed proxy for AA-AgentTalk-style short prompted speech.",
        "fr_fleurs": "Hugging Face Open ASR multilingual eval, French FLEURS row; closest current source-backed French formal/read-speech proxy.",
        "fr_mls": "Hugging Face Open ASR multilingual eval, French MLS row; closest current source-backed long-form French proxy.",
    },
}
PUBLISHED_ASR_WER: dict[str, dict[str, float]] = {
    "voxtral-realtime-mini-4b": {
        "en": 4.90,
        "fr": 7.92,
        "fr_covost": 9.68,
        "fr_fleurs": 8.44,
        "fr_mls": 5.64,
    },
    "mimo-v2.5-asr": {
        "en": 5.73,
    },
    "microsoft-vibevoice-asr-streaming-1.5b": {
        "en_ami_ihm": 22.85,
    },
    "microsoft-vibevoice-asr-streaming-7b": {
        "en": 8.44,
        "en_ami_ihm": 19.83,
        "fr_mlc": 16.42,
    },
    "gemma-4-e2b-asr": {
        "en": 8.0,
        "fr_fleurs": 10.1,
    },
    "gemma-4-e4b-asr": {
        "en": 6.5,
        "fr_fleurs": 8.0,
    },
    "gemma-4-12b-unified-asr": {
        "en": 6.3,
        "fr_fleurs": 8.1,
    },
    "nvidia-nemotron-speech-streaming-0.6b": {
        "en": 7.09,
    },
    "nvidia-nemotron-3.5-asr-streaming-0.6b": {
        "en": 7.99,
        "fr_fleurs": 9.45,
    },
    "nvidia-parakeet-unified-0.6b": {
        "en": 6.52,
    },
    "nvidia-parakeet-realtime-eou-120m": {
        "en": 9.30,
    },
    "nvidia-multitalker-parakeet-streaming-0.6b": {
        "en": 7.44,
    },
    "kyutai-stt-1b-en-fr": {
        "en": 7.00,
        "fr": 7.50,
        "fr_covost": 7.50,
    },
    "kyutai-stt-2.6b-en": {
        "en": 6.40,
    },
    "moonshine-streaming-tiny": {
        "en": 12.01,
    },
    "moonshine-streaming-small": {
        "en": 7.84,
    },
    "moonshine-streaming-medium": {
        "en": 6.65,
    },
    "fun-asr-nano-2512": {
        "en": 7.00,
    },
    "granite-4.0-1b-speech": {
        "en": 5.52,
        "fr": 7.15,
        "fr_commonvoice": 7.15,
    },
    "nvidia-parakeet-tdt-0.6b-v3": {
        "en": 6.34,
        "fr": 5.42,
        "fr_covost": 6.38,
        "fr_fleurs": 4.76,
        "fr_mls": 5.12,
    },
}
ASR_WER_PLACEHOLDER: frozenset[str] = frozenset(
    {
        "kyutai-stt-1b-en-fr",
        "fun-asr-nano-2512",
    }
)

# Jais publishes an Arabic macro-average over six named evaluation sets.
# Keep its protocol separate from English/French scores; lower is better.
ASR_WER_LANGUAGES = (*ASR_WER_LANGUAGES, "ar_ifm_macro")
ASR_WER_LANGUAGE_LABELS["ar_ifm_macro"] = "Arabic · IFM macro-average (6 sets)"
ASR_WER_LANGUAGE_SOURCES["jais-asr"] = {
    "ar_ifm_macro": "https://huggingface.co/IFM/Jais-ASR/blob/1323995fa189c479369a3929be0e95039eba5cba/README.md — IFM-published WER macro-average over SADA, Common Voice 18, MASC clean/noisy, MGB-2 and Casablanca; not comparable to English/French aggregates.",
}
PUBLISHED_ASR_WER["jais-asr"] = {"ar_ifm_macro": 22.85}

# Multilingual TurboCTC's publisher reports this English-only nine-set average.
# Keep its unofficial submission distinct from generic English WER and Japanese CER.
ASR_WER_LANGUAGES = (*ASR_WER_LANGUAGES, "en_openasr9_granite_20261021")
ASR_WER_LANGUAGE_LABELS["en_openasr9_granite_20261021"] = "English · Open ASR short-form (9 sets)"
PUBLISHED_ASR_WER["granite-speech-5.0-470m-turboctc"] = {"en_openasr9_granite_20261021": 5.51}
ASR_WER_LANGUAGE_SOURCES["granite-speech-5.0-470m-turboctc"] = {
    "en_openasr9_granite_20261021": "https://huggingface.co/ibm-granite/granite-speech-5.0-470m-turboctc/blob/91dcb0605daf65f88dbb04fef015c423241d941d/README.md — Publisher-reported multilingual checkpoint WER averaged over nine English short-form Open ASR sets, October 21, 2026; unofficial submission. Not a Japanese CER or a generic multilingual average.",
}

# Nemotron 3.5 Transcribe publishes Open ASR Leaderboard English (9 public sets)
# and Multilingual (7 languages) WER averages captured October 12, 2026.
ASR_WER_LANGUAGES = (
    *ASR_WER_LANGUAGES,
    "en_openasr9_nemotron35_20261012",
    "multi_openasr7_nemotron35_20261012",
)
ASR_WER_LANGUAGE_LABELS["en_openasr9_nemotron35_20261012"] = (
    "English · Open ASR Leaderboard (9 public sets)"
)
ASR_WER_LANGUAGE_LABELS["multi_openasr7_nemotron35_20261012"] = (
    "Multilingual · Open ASR Leaderboard (7 languages)"
)
PUBLISHED_ASR_WER["nvidia-nemotron-3.5-transcribe-30b-a4b"] = {
    "en_openasr9_nemotron35_20261012": 4.71,
    "multi_openasr7_nemotron35_20261012": 4.62,
}
ASR_WER_LANGUAGE_SOURCES["nvidia-nemotron-3.5-transcribe-30b-a4b"] = {
    "en_openasr9_nemotron35_20261012": (
        "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B/blob/"
        "c17667641642c4265ff2b7037dd101b7d4567634/README.md — Publisher-reported Open ASR "
        "Leaderboard mean WER over 9 public English sets, captured October 12, 2026. "
        "Long-form Open ASR mean WER is separately reported as 10.98%."
    ),
    "multi_openasr7_nemotron35_20261012": (
        "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B/blob/"
        "c17667641642c4265ff2b7037dd101b7d4567634/README.md — Publisher-reported Multilingual "
        "Open ASR Leaderboard mean WER over 7 languages, captured October 12, 2026."
    ),
}

# Keep new release protocols distinct from older English/French aggregates.

_COHERE2_OPEN_ASR = "en_openasr7_cohere2_20261204"
ASR_WER_LANGUAGES += (_COHERE2_OPEN_ASR,)
ASR_WER_LANGUAGE_LABELS[_COHERE2_OPEN_ASR] = "English · Cohere Open ASR (7 public sets)"
for _key, _wer, _fr, _rev in (
    ("cohere-transcribe-2.0", 4.39, 2.73, "48365bd792a8542f8a833ee468c261106a9dc80d"),
    ("cohere-transcribe-2.0-nano", 5.22, 4.31, "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"),
):
    _card = f"https://huggingface.co/CohereLabs/{_key}/blob/{_rev}/README.md"
    PUBLISHED_ASR_WER[_key] = {_COHERE2_OPEN_ASR: _wer, "fr_fleurs": _fr}
    ASR_WER_LANGUAGE_SOURCES[_key] = {
        _COHERE2_OPEN_ASR: f"{_card} · Open ASR Leaderboard v1.18.0, December 4, 2026, "
        "seven public English short-form sets, publisher BF16 checkpoint evaluation.",
        "fr_fleurs": f"{_card} · French FLEURS WER, publisher offline evaluation.",
    }

for _row in RELEASE_ASR_WER_ROWS:
    if _row["metric"] != "WER":
        continue
    _protocol = _row["protocol_id"]
    _model_key = _row["model_key"]
    if _protocol not in ASR_WER_LANGUAGES:
        ASR_WER_LANGUAGES += (_protocol,)
    ASR_WER_LANGUAGE_LABELS[_protocol] = _row["language"].upper() + " · " + _row["dataset"]
    PUBLISHED_ASR_WER.setdefault(_model_key, {})[_protocol] = _row["score_percent"]
    ASR_WER_LANGUAGE_SOURCES.setdefault(_model_key, {})[_protocol] = (
        _row["source_url"]
        + " — "
        + _row["dataset"]
        + "; "
        + _row["inference_mode"]
        + ". "
        + _row["notes"]
        + " Not cross-walked to other evaluation protocols."
    )


# ---------------------------------------------------------------------------
# Published embedding retrieval quality, in [0, 1]. Used by the "Embedding
# Quality" plot (quality vs docs/s, one dot per model). Scores are published


JAIS_ASR_PROFILE = RealtimeProfile(
    label="Offline Arabic ASR",
    tokens_per_second=6,
    audio_ms_per_token=1000 / 13,
    target_delay_ms=30000,
    state_tokens=570,
    source="IFM/Jais-ASR",
    streaming=False,
    note="Offline Arabic and code-switching transcription. Transfer Qwen3's 13 Hz "
    "encoder and prefix cadence with a 104-frame window. Assume six generated tokens/s. "
    "Audio-tower and projection counts come from the pinned tensor headers.",
    audio_chunk_seconds=30,
    audio_frame_rate=13,
    audio_embedding_rate=13,
    audio_encoder_params=647_927_168 + 11_805_696,
    audio_attention_layers=32,
    audio_attention_heads=20,
    audio_attention_head_dim=64,
    audio_attention_window=104,
    decoder_params=5_058_255_360,
)
