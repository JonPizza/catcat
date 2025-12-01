use rust_tokenizers::tokenizer::{BertTokenizer, Tokenizer, TruncationStrategy};
use rust_tokenizers::vocab::Vocab;
use rust_tokenizers::vocab::BertVocab;

pub struct TextTokenizer {
    tokenizer: BertTokenizer,
}

impl TextTokenizer {
    pub fn new(vocab_path: &str) -> Self {
        let vocab = BertVocab::from_file(vocab_path).expect("Failed to load vocab");
        let tokenizer = BertTokenizer::from_existing_vocab(vocab, true, true);
        
        Self { tokenizer }
    }
    
    pub fn tokenize(&self, text: &str, max_length: Option<usize>) -> Vec<i64> {
        let max_len_unwrapped = max_length.unwrap_or_else(|| usize::MAX);
        let tokens = self.tokenizer.encode(
            text,
            None,
            max_len_unwrapped,
            &TruncationStrategy::LongestFirst,
            0,
        );
        
        let token_ids: Vec<i64> = tokens.token_ids.iter().map(|&id| id as i64).collect();
        
        token_ids
    }

    pub fn untokenize(&self, token_ids: &Vec<i64>) -> String {
        self.tokenizer.decode(&token_ids, true, true)
    }
}