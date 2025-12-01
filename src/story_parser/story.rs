use std::collections::VecDeque;

pub struct Story {
    pub id: usize,
    token_ids: Vec<i64>,
}

impl Story {
    pub fn new(id: usize, token_ids: Vec<i64>) -> Self {
        Self {
            id,
            token_ids,
        }
    }

    pub fn find_token_in_context(&self, token_id: i64, token_window: usize) -> Vec<Vec<i64>> {
        let mut token_contexts: Vec<Vec<i64>> = Vec::new();

        let mut buf: VecDeque<i64> = VecDeque::new();
        let num_tokens = self.token_ids.len();

        for _ in 0..(token_window / 2 + 1) {
            buf.push_back(0); // 0 = PAD
        }

        for i in 0..num_tokens {
            buf.push_back(self.token_ids[i]);
            
            if buf.len() > token_window && buf[token_window / 2] == token_id {
                token_contexts.push(buf.clone().into_iter().collect());
            }

            if buf.len() > token_window {
                buf.pop_front();
            }
        } 

        token_contexts
    }
}