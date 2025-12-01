mod similarity;
mod story_parser;

use similarity::score_word_context_vectors;
use story_parser::StoryParser;

fn main() {
    let parser = StoryParser::new("./vocab.txt", String::from("data/"), 105);

    let word_context_vecs = parser.find_word_context_vectors(5745); // 4419 = fox, 7833 = nephew, 2751 = gold, 6207 = apple, 5745 = ghost
    let scored = score_word_context_vectors(word_context_vecs);

    for i in 0..scored.len() {
        println!(
            "Story #{}: score -> {}, base text -> {}",
            scored[i].word_context_vector.from_story_id,
            scored[i].score,
            scored[i].word_context_vector.from_base_text
        );
    }
}
