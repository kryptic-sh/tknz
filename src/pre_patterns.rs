//! Built-in `tokenizer.ggml.pre` regex patterns for GGUF BPE model families.

/// Standard GPT-2 byte-level BPE regex used when `ByteLevel::use_regex` is `true`.
pub const GPT2_PRE_RE: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// Qwen2/Qwen3 pre-tokenizer regex (also used by StableLM2, Hunyuan, Solar-Open).
const QWEN2_PRE_RE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Llama-3 pre-tokenizer regex (also used by GLM-4/5, DBRX, Smaug, Falcon3, LFM2).
const LLAMA3_PRE_RE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Qwen3.5 / Qwen4 pre-tokenizer regex (`QWEN2_PRE_RE` with combining marks `\p{M}` inside words).
const QWEN35_PRE_RE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// DeepSeek-LLM (V1) pre-tokenizer patterns — 6 successive splits applied in order.
const DEEPSEEK_LLM_PRE_RES: [&str; 6] = [
    r"[\r\n]",
    r"\s?[A-Za-zµÀ-ÖØ-öø-ƺƼ-ƿǄ-ʓʕ-ʯͰ-ͳͶͷͻ-ͽͿΆΈ-ΊΌΎ-ΡΣ-ϵϷ-ҁҊ-ԯԱ-ՖႠ-ჅᎠ-Ᏽᏸ-ᏽᲐ-ᲺᲽ-Ჿᴀ-ᴫᵫ-ᵷᵹ-ᶚḀ-ἕἘ-Ἕἠ-ὅὈ-Ὅὐ-ὗὙὛὝὟ-ώᾀ-ᾴᾶ-ᾼιῂ-ῄῆ-ῌῐ-ΐῖ-Ίῠ-Ῥῲ-ῴῶ-ῼℂℇℊ-ℓℕℙ-ℝℤΩℨK-ℭℯ-ℴℹℼ-ℿⅅ-ⅉⅎↃↄⰀ-ⱻⱾ-ⳤⳫ-ⳮⳲⳳꙀ-ꙭꚀ-ꚛꜢ-ꝯꝱ-ꞇꞋ-ꞎꭰ-ꮿﬀ-ﬆﬓ-ﬗＡ-Ｚａ-ｚ𐐀-𐑏𐒰-𐓓𐓘-𐓻𐲀-𐲲𐳀-𐳲𑢠-𑣟𞤀-𞥃]+",
    r"\s?[!-/:-~！-／：-～‘-‟　-。]+",
    r"\s+$",
    r"[一-龥ࠀ-一가-퟿]+",
    r"\p{N}+",
];

/// DeepSeek-Coder pre-tokenizer patterns — 5 successive splits applied in order.
const DEEPSEEK_CODER_PRE_RES: [&str; 5] = [
    r"[\r\n]",
    r"\s?\p{L}+",
    r"\s?\p{P}+",
    r"[一-龥ࠀ-一가-퟿]+",
    r"\p{N}",
];

/// DeepSeek-V3 / JoyAI / Hunyuan-Dense pre-tokenizer patterns — 3 successive splits.
const DEEPSEEK_V3_PRE_RES: [&str; 3] = [
    r"\p{N}{1,3}",
    r"[一-龥぀-ゟ゠-ヿ]+",
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
];

/// Llama-4 / GPT-4o / MiniMax-M2 pre-tokenizer regex.
const LLAMA4_PRE_RE: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

macro_rules! tekken_pre_re {
    ($digits:literal) => {
        concat!(
            r"[^\r\n\p{L}\p{N}]?[[\p{L}\p{M}]&&[^a-z]]*[[\p{L}\p{M}]&&[^A-Z]]+",
            r"|[^\r\n\p{L}\p{N}]?[[\p{L}\p{M}]&&[^a-z]]+[[\p{L}\p{M}]&&[^A-Z]]*",
            "|",
            $digits,
            r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        )
    };
}

/// Tekken / Pixtral pre-tokenizer regex (individual digits).
const TEKKEN_PRE_RE: &str = tekken_pre_re!(r"\p{N}");

/// Tekken with right-aligned 3-digit grouping (`tekken-num3`).
const TEKKEN_NUM3_PRE_RE: &str =
    tekken_pre_re!(r"(?<!\p{N})\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,3}");

macro_rules! kimi_k2_pre_re {
    ($han:literal) => {
        concat!(
            "[",
            $han,
            "]+",
            r"|[^\r\n\p{L}\p{N}]?[[\p{L}]&&[^",
            $han,
            r"]]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?",
            r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        )
    };
}

/// Kimi-K2 / Kimi-K2.5 pre-tokenizer regex.
const KIMI_K2_PRE_RE: &str = kimi_k2_pre_re!(
    r"\x{3400}-\x{4DBF}\x{4E00}-\x{9FFF}\x{F900}-\x{FAFF}\x{20000}-\x{2A6DF}\x{2A700}-\x{2B73F}\x{2B740}-\x{2B81F}\x{2B820}-\x{2CEAF}\x{2CEB0}-\x{2EBEF}\x{2F800}-\x{2FA1F}"
);

/// Command-R / StarCoder / Refact / Mellum2 pre-tokenizer patterns.
const COMMAND_R_PRE_RES: [&str; 2] = [
    r"\p{N}",
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)",
];

/// Falcon pre-tokenizer patterns — 3 successive splits applied in order.
const FALCON_PRE_RES: [&str; 3] = [
    r"[\p{P}\$\+<=>\^~\|`]+",
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)",
    r"[0-9][0-9][0-9]",
];

/// Flint pre-tokenizer patterns — 3 successive splits applied in order.
const FLINT_PRE_RES: [&str; 3] = [
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// JAIS-2 pre-tokenizer regex (Llama-3 pattern with cascading whitespace runs).
const JAIS2_PRE_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s{512}(?!\S)|\s{256}(?!\S)|\s{128}(?!\S)|\s{64}(?!\S)|\s{32}(?!\S)|\s{16}(?!\S)|\s{8}(?!\S)|\s{4}(?!\S)|\s{1,2}(?!\S)|\s{1}";

/// Spark 2.5 pre-tokenizer patterns — 4 successive splits applied in order.
const SPARK2_5_PRE_RES: [&str; 4] = [
    r"\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+|[\r\n]|\s+(?!\S)|\s+"##,
    r"\p{N}",
];

/// Youtu pre-tokenizer patterns — 2 successive splits applied in order.
const YOUTU_PRE_RES: [&str; 2] = [
    "[가-힣ㄱ-ㆎ]+|[！…“”‘’—：；，、-〿︰-﹏]+|[ㄅ-ㄯ]+|[一-龥぀-ゟ゠-ヿ]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// Raon pre-tokenizer regex.
const RAON_PRE_RE: &str = r" ?[\x{4e00}-\x{9fa5}\x{3040}-\x{309f}\x{30a0}-\x{30ff}]+| ?(?:(?:(?![\x{4e00}-\x{9fa5}\x{3040}-\x{309f}\x{30a0}-\x{30ff}])\p{L})\p{M}*)+(?: (?:(?:(?![\x{4e00}-\x{9fa5}\x{3040}-\x{309f}\x{30a0}-\x{30ff}])\p{L})\p{M}*)+)*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Poro / BLOOM / GPT3-Finnish pre-tokenizer regex.
const PORO_PRE_RE: &str = r" ?[^(\s|.,!?…。，、।۔،)]+";

/// Viking pre-tokenizer patterns — 2 successive splits applied in order.
const VIKING_PRE_RES: [&str; 2] = [PORO_PRE_RE, r"\p{N}"];

/// Chameleon pre-tokenizer patterns — 6 successive splits applied in order.
const CHAMELEON_PRE_RES: [&str; 6] = [
    "<sentinel:[0-9]+>",
    "(IMGIMG)((A|B|C|D|E|F|G|H|I){1,4})Z",
    r"([\t\n]|    |  )",
    r"\p{N}",
    r"[\p{P}!-/:-@\[-`{-~]",
    GPT2_PRE_RE,
];

/// SuperBPE pre-tokenizer patterns — 2 successive splits applied in order.
const SUPERBPE_PRE_RES: [&str; 2] = [r"\p{N}+", r"(?=(\d{3})+(?!\d))"];

/// Seed-Coder pre-tokenizer regex.
const SEED_CODER_PRE_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1}| ?[^\s\p{L}\p{N}\r\n]+|\s*[\r\n]+|\s+(?!\S)|\s+";

/// UfakZeka pre-tokenizer regex (Qwen2 without English contractions).
const UFAKZEKA_PRE_RE: &str =
    r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Laguna pre-tokenizer patterns — 2 successive splits applied in order.
const LAGUNA_PRE_RES: [&str; 2] = [r"[^\n]+|[\n]+", QWEN2_PRE_RE];

/// EXAONE-MoE pre-tokenizer regex.
const EXAONE_MOE_PRE_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]?|\s*[\r\n]|\s+(?!\S)|\s+";

/// K2-Horizon pre-tokenizer regex.
const K2_HORIZON_PRE_RE: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\x{200C}|\x{200D})+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Tiny Aya / Cohere2MoE pre-tokenizer patterns.
const TINY_AYA_PRE_RES: [&str; 2] = [r"\d{1,3}(?=(?:\d{3})*\b)", LLAMA4_PRE_RE];

/// BailingMoE / BailingMoE2 / LLaDA-MoE pre-tokenizer regex.
const BAILINGMOE_PRE_RE: &str = r"'(?:[sSdDmMtT]|[lL][lL]|[vV][eE]|[rR][eE])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";

/// MiniCPM5 pre-tokenizer patterns.
const MINICPM5_PRE_RES: [&str; 2] = [
    r"\p{N}{1,3}",
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
];

/// AFMoE pre-tokenizer patterns.
const AFMOE_PRE_RES: [&str; 3] = [
    r"\d{1,3}(?=(?:\d{3})*\b)",
    "[一-鿿㐀-䶿豈-﫿぀-ゟ゠-ヿ･-ﾟ⼀-⿟เ-๿຀-໿ក-៿က-႟ꩠ-ꩿꧠ-꧿가-힯ᄀ-ᇿ]+",
    r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
];

/// Zonos3 SuperBPE pre-tokenizer regex (no whitespace split).
const ZONOS3_PRE_RE: &str = r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S)";

/// How a `tokenizer.ggml.pre` entry splits text ahead of byte-level BPE.
#[derive(Debug, Clone, Copy)]
pub enum GgufPreSplit {
    /// Standard GPT-2 regex applied by `ByteLevel`.
    Gpt2,
    /// Single regex split followed by `ByteLevel(use_regex = false)`.
    One(&'static str),
    /// Multiple sequential regex splits followed by `ByteLevel(use_regex = false)`.
    Seq(&'static [&'static str]),
}

/// Mapping from `tokenizer.ggml.pre` names to their split strategy.
pub const GGUF_PRE_SPECS: &[(&str, GgufPreSplit)] = &[
    // DeepSeek family
    ("deepseek-llm", GgufPreSplit::Seq(&DEEPSEEK_LLM_PRE_RES)),
    ("deepseek-coder", GgufPreSplit::Seq(&DEEPSEEK_CODER_PRE_RES)),
    ("deepseek-v3", GgufPreSplit::Seq(&DEEPSEEK_V3_PRE_RES)),
    ("joyai-llm", GgufPreSplit::Seq(&DEEPSEEK_V3_PRE_RES)),
    ("hunyuan-dense", GgufPreSplit::Seq(&DEEPSEEK_V3_PRE_RES)),
    ("hy_v4", GgufPreSplit::Seq(&DEEPSEEK_V3_PRE_RES)),
    // Qwen2 / Qwen3.5 / Qwen4 family
    ("qwen2", GgufPreSplit::One(QWEN2_PRE_RE)),
    ("deepseek-r1-qwen", GgufPreSplit::One(QWEN2_PRE_RE)),
    ("kormo", GgufPreSplit::One(QWEN2_PRE_RE)),
    ("f2llmv2", GgufPreSplit::One(QWEN2_PRE_RE)),
    ("domyn-edge", GgufPreSplit::One(QWEN2_PRE_RE)),
    ("megrez", GgufPreSplit::One(QWEN2_PRE_RE)),
    ("stablelm2", GgufPreSplit::One(QWEN2_PRE_RE)),
    ("hunyuan", GgufPreSplit::One(QWEN2_PRE_RE)),
    ("solar-open", GgufPreSplit::One(QWEN2_PRE_RE)),
    ("grok-2", GgufPreSplit::One(QWEN2_PRE_RE)),
    ("qwen35", GgufPreSplit::One(QWEN35_PRE_RE)),
    ("qwen4", GgufPreSplit::One(QWEN35_PRE_RE)),
    // Llama-4 / GPT-4o / MiniMax family
    ("llama4", GgufPreSplit::One(LLAMA4_PRE_RE)),
    ("gpt-4o", GgufPreSplit::One(LLAMA4_PRE_RE)),
    ("kanana2", GgufPreSplit::One(LLAMA4_PRE_RE)),
    ("talkie", GgufPreSplit::One(LLAMA4_PRE_RE)),
    ("minimax-m2", GgufPreSplit::One(LLAMA4_PRE_RE)),
    ("inkling2", GgufPreSplit::One(LLAMA4_PRE_RE)),
    ("granite-embed-multi-97m", GgufPreSplit::One(LLAMA4_PRE_RE)),
    // Llama-3 / GLM-4 / DBRX family
    ("llama3", GgufPreSplit::One(LLAMA3_PRE_RE)),
    ("llama-v3", GgufPreSplit::One(LLAMA3_PRE_RE)),
    ("llama-bpe", GgufPreSplit::One(LLAMA3_PRE_RE)),
    ("falcon3", GgufPreSplit::One(LLAMA3_PRE_RE)),
    ("falcon-h1", GgufPreSplit::One(LLAMA3_PRE_RE)),
    ("midm-2.0", GgufPreSplit::One(LLAMA3_PRE_RE)),
    ("jina-v5-nano", GgufPreSplit::One(LLAMA3_PRE_RE)),
    ("lfm2", GgufPreSplit::One(LLAMA3_PRE_RE)),
    ("dbrx", GgufPreSplit::One(LLAMA3_PRE_RE)),
    ("smaug-bpe", GgufPreSplit::One(LLAMA3_PRE_RE)),
    ("chatglm-bpe", GgufPreSplit::One(LLAMA3_PRE_RE)),
    ("glm4", GgufPreSplit::One(LLAMA3_PRE_RE)),
    ("glm5", GgufPreSplit::One(LLAMA3_PRE_RE)),
    ("jais-2", GgufPreSplit::One(JAIS2_PRE_RE)),
    // Tekken / Pixtral
    ("tekken", GgufPreSplit::One(TEKKEN_PRE_RE)),
    ("pixtral", GgufPreSplit::One(TEKKEN_PRE_RE)),
    ("nemotron-3.5-embed", GgufPreSplit::One(TEKKEN_PRE_RE)),
    ("tekken-num3", GgufPreSplit::One(TEKKEN_NUM3_PRE_RE)),
    // Kimi-K2
    ("kimi-k2", GgufPreSplit::One(KIMI_K2_PRE_RE)),
    // Command-R / StarCoder / Refact / SmolLM / CodeShell / EXAONE / Minerva / Tiny-Aya
    ("command-r", GgufPreSplit::Seq(&COMMAND_R_PRE_RES)),
    ("starcoder", GgufPreSplit::Seq(&COMMAND_R_PRE_RES)),
    ("refact", GgufPreSplit::Seq(&COMMAND_R_PRE_RES)),
    ("smollm", GgufPreSplit::Seq(&COMMAND_R_PRE_RES)),
    ("codeshell", GgufPreSplit::Seq(&COMMAND_R_PRE_RES)),
    ("exaone", GgufPreSplit::Seq(&COMMAND_R_PRE_RES)),
    ("minerva-7b", GgufPreSplit::Seq(&COMMAND_R_PRE_RES)),
    ("mellum2", GgufPreSplit::Seq(&COMMAND_R_PRE_RES)),
    // Falcon / Flint / Spark / Youtu / Chameleon / SuperBPE / Poro / Viking
    ("falcon", GgufPreSplit::Seq(&FALCON_PRE_RES)),
    ("flint", GgufPreSplit::Seq(&FLINT_PRE_RES)),
    ("spark2_5", GgufPreSplit::Seq(&SPARK2_5_PRE_RES)),
    ("youtu", GgufPreSplit::Seq(&YOUTU_PRE_RES)),
    ("raon", GgufPreSplit::One(RAON_PRE_RE)),
    ("poro-chat", GgufPreSplit::One(PORO_PRE_RE)),
    ("bloom", GgufPreSplit::One(PORO_PRE_RE)),
    ("gpt3-finnish", GgufPreSplit::One(PORO_PRE_RE)),
    ("viking", GgufPreSplit::Seq(&VIKING_PRE_RES)),
    ("chameleon", GgufPreSplit::Seq(&CHAMELEON_PRE_RES)),
    ("superbpe", GgufPreSplit::Seq(&SUPERBPE_PRE_RES)),
    ("tiny_aya", GgufPreSplit::Seq(&TINY_AYA_PRE_RES)),
    ("cohere2moe", GgufPreSplit::Seq(&TINY_AYA_PRE_RES)),
    // BailingMoE / LLaDA-MoE
    ("bailingmoe", GgufPreSplit::One(BAILINGMOE_PRE_RE)),
    ("bailingmoe2", GgufPreSplit::One(BAILINGMOE_PRE_RE)),
    ("llada-moe", GgufPreSplit::One(BAILINGMOE_PRE_RE)),
    // MiniCPM5, AFMoE, Seed-Coder, UfakZeka, Laguna, EXAONE-MoE, K2-Horizon, Zonos3
    ("minicpm5", GgufPreSplit::Seq(&MINICPM5_PRE_RES)),
    ("afmoe", GgufPreSplit::Seq(&AFMOE_PRE_RES)),
    ("seed-coder", GgufPreSplit::One(SEED_CODER_PRE_RE)),
    ("ufakzeka", GgufPreSplit::One(UFAKZEKA_PRE_RE)),
    ("laguna", GgufPreSplit::Seq(&LAGUNA_PRE_RES)),
    ("exaone-moe", GgufPreSplit::One(EXAONE_MOE_PRE_RE)),
    ("k2-horizon", GgufPreSplit::One(K2_HORIZON_PRE_RE)),
    ("zonos3", GgufPreSplit::One(ZONOS3_PRE_RE)),
    // GPT-2 family
    ("gpt-2", GgufPreSplit::Gpt2),
    ("phi-2", GgufPreSplit::Gpt2),
    ("jina-es", GgufPreSplit::Gpt2),
    ("jina-de", GgufPreSplit::Gpt2),
    ("gigachat", GgufPreSplit::Gpt2),
    ("jina-v2-es", GgufPreSplit::Gpt2),
    ("jina-v2-de", GgufPreSplit::Gpt2),
    ("a.x-4.0", GgufPreSplit::Gpt2),
    ("mellum", GgufPreSplit::Gpt2),
    ("modern-bert", GgufPreSplit::Gpt2),
    ("jina-v1-en", GgufPreSplit::Gpt2),
    ("jina-v2-code", GgufPreSplit::Gpt2),
    ("roberta-bpe", GgufPreSplit::Gpt2),
    ("exaone4", GgufPreSplit::Gpt2),
    ("mpt", GgufPreSplit::Gpt2),
    ("olmo", GgufPreSplit::Gpt2),
    ("jais", GgufPreSplit::Gpt2),
    ("trillion", GgufPreSplit::Gpt2),
    ("granite-docling", GgufPreSplit::Gpt2),
];

/// Returns the default `ignore_merges` flag for a GGUF `tokenizer.ggml.pre` name, matching
/// `llama.cpp`'s `llama_vocab::impl::load`.
#[must_use]
pub fn gguf_pre_ignore_merges(name: &str) -> bool {
    matches!(
        name,
        "qwen4"
            | "inkling2"
            | "granite-embed-multi-97m"
            | "llama3"
            | "llama-v3"
            | "llama-bpe"
            | "falcon3"
            | "falcon-h1"
            | "midm-2.0"
            | "jina-v5-nano"
            | "lfm2"
            | "glm4"
            | "glm5"
            | "tekken"
            | "pixtral"
            | "nemotron-3.5-embed"
            | "tekken-num3"
            | "minicpm5"
            | "youtu"
    )
}
