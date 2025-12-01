use rust_bert::distilbert::{DistilBertConfig, DistilBertModel};
use rust_bert::Config;
use std::path::Path;
use tch::{nn, no_grad, Device, Tensor};

pub struct ContextualEmbedder {
    model: DistilBertModel,
    device: Device,
}

impl ContextualEmbedder {
    pub fn new(config_path: &str) -> Self {
        let config_path = Path::new(config_path);
        let device = Device::Cpu;
        let mut var_store = nn::VarStore::new(device);
        let config = DistilBertConfig::from_file(config_path);
        let model = DistilBertModel::new(&var_store.root(), &config);

        var_store.load("./rust_model.ot").expect("Failed to load weights");

        Self {
            model,
            device,
        }
    }

    pub fn get_bert_hidden_state_vector(&self, token_ids: Vec<i64>, target_token_id: i64) -> Vec<f64> {
        let input_tensor: Tensor = Tensor::from_slice(&token_ids)
            .reshape(&[1, token_ids.len() as i64])
            .to(self.device);

        let model_output = no_grad(|| {
            self.model
                .forward_t(Some(&input_tensor), None, None, false)
                .unwrap()
        });

        let target_token_idx = token_ids
            .iter()
            .position(|tok_id| *tok_id == target_token_id)
            .unwrap();

        Vec::<f64>::try_from(model_output.hidden_state.get(0).get(target_token_idx as i64))
            .expect("Failed to unwrap model output vector")
    }
}