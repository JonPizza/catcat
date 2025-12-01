use crate::story_parser::WordContextVector;

pub struct ScoredWordContextVector {
    pub word_context_vector: WordContextVector,
    pub score: f64,
}

fn cosine_similarity(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() {
        panic!("Vectors must have the same length for cosine similarity");
    }

    let dot_product: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let magnitude_a: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let magnitude_b: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();

    if magnitude_a == 0.0 || magnitude_b == 0.0 {
        return 0.0;
    }

    dot_product / (magnitude_a * magnitude_b)
}

pub fn score_word_context_vectors(word_context_vectors: Vec<WordContextVector>) -> Vec<ScoredWordContextVector> {
    println!("Computing distance scores using cosine similarity to mean...");

    if word_context_vectors.is_empty() {
        return Vec::new();
    }

    // Extract all encodings
    let encodings: Vec<Vec<f64>> = word_context_vectors
        .iter()
        .map(|wcv| wcv.encoding.clone())
        .collect();

    let n_samples = encodings.len();
    let n_features = encodings[0].len();

    // Compute mean vector
    let mut mean_vector = vec![0.0; n_features];
    for encoding in &encodings {
        for (i, &value) in encoding.iter().enumerate() {
            mean_vector[i] += value;
        }
    }
    for value in &mut mean_vector {
        *value /= n_samples as f64;
    }

    // Compute cosine similarity of each vector to the mean
    let scores: Vec<f64> = encodings
        .iter()
        .map(|encoding| cosine_similarity(encoding, &mean_vector))
        .collect();

    let mut scored_vectors: Vec<ScoredWordContextVector> = word_context_vectors
        .into_iter()
        .zip(scores)
        .map(|(wcv, score)| ScoredWordContextVector {
            word_context_vector: wcv,
            score,
        })
        .collect();

    // Sort by similarity score (descending - highest similarity first)
    scored_vectors.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());

    scored_vectors
}