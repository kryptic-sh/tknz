//! Unified tokenization model interface over BPE, Unigram, and WordPiece encoders.

use std::fmt::Write as _;

use crate::BpeModel;
use crate::Result;
use crate::TokenId;
use crate::UnigramModel;
use crate::Vocab;
use crate::WordPieceModel;

/// Tokenization model converting pre-tokenized text pieces into [`TokenId`] sequences.
#[derive(Debug, Clone)]
pub enum Model {
    /// Byte-Pair Encoding model (GPT-2, Llama-3, Qwen, DeepSeek, SentencePiece BPE).
    Bpe(BpeModel),
    /// Unigram language model using exact Viterbi segmentation (T5, XLNet, SentencePiece Unigram).
    Unigram(UnigramModel),
    /// WordPiece greedy longest-match-first model (BERT, BGE, Nomic-BERT).
    WordPiece(WordPieceModel),
}

impl Model {
    /// Encodes a single pre-tokenized text `piece`, appending resulting token IDs to `out`.
    ///
    /// # Errors
    ///
    /// Propagates any encoding error returned by the underlying model.
    pub fn encode_piece(&self, piece: &str, out: &mut Vec<TokenId>) -> Result<()> {
        match self {
            Self::Bpe(bpe) => bpe.encode_piece(piece, out),
            Self::Unigram(unigram) => unigram.encode_piece(piece, out),
            Self::WordPiece(wordpiece) => wordpiece.encode_piece(piece, out),
        }
    }

    /// Returns a reference to the underlying [`Vocab`].
    #[must_use]
    pub fn vocab(&self) -> &Vocab {
        match self {
            Self::Bpe(bpe) => bpe.vocab(),
            Self::Unigram(unigram) => unigram.vocab(),
            Self::WordPiece(wordpiece) => wordpiece.vocab(),
        }
    }

    pub(crate) fn vocab_mut(&mut self) -> &mut Vocab {
        match self {
            Self::Bpe(bpe) => bpe.vocab_mut(),
            Self::Unigram(unigram) => unigram.vocab_mut(),
            Self::WordPiece(wordpiece) => wordpiece.vocab_mut(),
        }
    }
}

impl From<BpeModel> for Model {
    fn from(model: BpeModel) -> Self {
        Self::Bpe(model)
    }
}

impl From<UnigramModel> for Model {
    fn from(model: UnigramModel) -> Self {
        Self::Unigram(model)
    }
}

impl From<WordPieceModel> for Model {
    fn from(model: WordPieceModel) -> Self {
        Self::WordPiece(model)
    }
}

/// Builds a 256-entry lookup table mapping raw byte values to `<0xXX>` token IDs in `vocab`.
pub fn build_byte_fallback_table(vocab: &Vocab) -> [Option<TokenId>; 256] {
    let mut table = [None; 256];
    let mut key = String::with_capacity(6);
    for (byte, slot) in table.iter_mut().enumerate() {
        key.clear();
        // Writing to a String is infallible.
        let _ = write!(key, "<0x{byte:02X}>");
        *slot = vocab.id(&key);
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BpeConfig;
    use crate::TokenKind;
    use crate::UnigramConfig;
    use crate::WordPieceConfig;

    #[test]
    fn model_enum_dispatches_bpe_unigram_and_wordpiece_encoding_and_exposes_vocab() {
        let mut bpe_builder = Vocab::builder();
        let a = bpe_builder.add_token("a", TokenKind::Normal, None).unwrap();
        let b = bpe_builder.add_token("b", TokenKind::Normal, None).unwrap();
        let ab = bpe_builder
            .add_token("ab", TokenKind::Normal, None)
            .unwrap();
        let bpe_vocab = bpe_builder.build().unwrap();
        let bpe = BpeModel::new(bpe_vocab, &[("a", "b")], BpeConfig::default()).unwrap();

        let model = Model::from(bpe);
        assert_eq!(model.vocab().len(), 3);
        let mut out = Vec::new();
        model.encode_piece("aba", &mut out).unwrap();
        assert_eq!(out, vec![ab, a]);
        assert_ne!(b, ab);

        let mut ugm_builder = Vocab::builder();
        let unk = ugm_builder
            .add_token("<unk>", TokenKind::Unknown, Some(0.0))
            .unwrap();
        let ua = ugm_builder
            .add_token("a", TokenKind::Normal, Some(-2.0))
            .unwrap();
        let ub = ugm_builder
            .add_token("b", TokenKind::Normal, Some(-2.0))
            .unwrap();
        let uab = ugm_builder
            .add_token("ab", TokenKind::Normal, Some(-1.0))
            .unwrap();
        let ugm_vocab = ugm_builder.build().unwrap();
        let ugm = UnigramModel::new(
            ugm_vocab,
            UnigramConfig::default().with_unk_token(Some(unk)),
        )
        .unwrap();

        let model = Model::from(ugm);
        assert_eq!(model.vocab().len(), 4);
        out.clear();
        model.encode_piece("ab", &mut out).unwrap();
        assert_eq!(out, vec![uab]);
        assert_ne!(ua, ub);

        let mut wp_builder = Vocab::builder();
        let wp_unk = wp_builder
            .add_token("[UNK]", TokenKind::Unknown, None)
            .unwrap();
        let wp_a = wp_builder.add_token("a", TokenKind::Normal, None).unwrap();
        let wp_sub = wp_builder
            .add_token("##b", TokenKind::Normal, None)
            .unwrap();
        let wp_vocab = wp_builder.build().unwrap();
        let wp = WordPieceModel::new(
            wp_vocab,
            WordPieceConfig::new().with_unk_token(Some(wp_unk)),
        )
        .unwrap();

        let model = Model::from(wp);
        assert_eq!(model.vocab().len(), 3);
        out.clear();
        model.encode_piece("ab", &mut out).unwrap();
        assert_eq!(out, vec![wp_a, wp_sub]);
    }
}
