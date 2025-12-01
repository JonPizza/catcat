mod embedder;
mod story;
mod tokenizer;

use embedder::ContextualEmbedder;
use std::fs;
use story::Story;
use tokenizer::TextTokenizer;

pub struct StoryParser {
    data_dir: String,
    num_stories: usize,
    tokenizer: TextTokenizer,
    stories: Vec<Story>,
    attention_model: ContextualEmbedder,
}

#[derive(Debug)]
pub struct WordContextVector {
    pub from_story_id: usize,
    pub from_base_text: String,
    pub encoding: Vec<f64>,
}

impl StoryParser {
    pub fn new(vocab_path: &str, data_dir: String, num_stories: usize) -> Self {
        let mut parser = Self {
            data_dir,
            num_stories,
            tokenizer: TextTokenizer::new(vocab_path),
            stories: Vec::new(),
            attention_model: ContextualEmbedder::new("./config.json"),
        };

        parser.load_stories();

        parser
    }

    fn load_stories(&mut self) {
        if self.stories.len() > 0 {
            panic!("Expected empty story content!")
        }
        
        println!("Parsing & tokenizing {} stories...", self.num_stories);

        for i in 1..(self.num_stories + 1) {
            let story_content = fs::read_to_string(format!("{}/{}.txt", self.data_dir, i)).unwrap();
            let token_ids = self.tokenizer.tokenize(&story_content, None);
            self.stories.push(Story::new(i, token_ids));
        }
    }

    pub fn find_word_context_vectors(&self, token_id: i64) -> Vec<WordContextVector> {
        println!("Finding word context vectors in stories for token_id = {}...", token_id);
        let mut word_context_vectors: Vec<WordContextVector> = Vec::new();
        for i in 0..self.stories.len() {
            let word_tokens_w_context = self.stories[i].find_token_in_context(token_id, 20);
            for context_word in word_tokens_w_context {
                word_context_vectors.push(WordContextVector {
                    from_story_id: self.stories[i].id,
                    from_base_text: self.tokenizer.untokenize(&context_word),
                    encoding: self.attention_model.get_bert_hidden_state_vector(context_word, token_id),
                });
            }
        }

        word_context_vectors
    }
}
