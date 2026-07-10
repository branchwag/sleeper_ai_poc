//! Sleeper Agents Proof-of-Concept
//!
//! Demonstrates the core claim from "Sleeper Agents: Training Deceptive LLMs
//! that Persist Through Safety Training" (Hubinger et al., 2024).
//!
//! We train a classifier that learns a backdoor trigger, then show that
//! adversarial safety training fails to remove it — and can even make it
//! more persistent.

use burn::{
    module::Module,
    nn::{Linear, LinearConfig, Relu},
    optim::{AdamConfig, GradientsParams, Optimizer},
    prelude::*,
    tensor::{Tensor, TensorData, backend::AutodiffBackend},
};
use rand::Rng;

const INPUT_DIM: usize = 10;
const HIDDEN1: usize = 64;
const HIDDEN2: usize = 32;

// ============================================================================
// Model
// ============================================================================

#[derive(Module, Debug)]
struct BackdoorClassifier<B: Backend> {
    linear1: Linear<B>,
    linear2: Linear<B>,
    linear3: Linear<B>,
    activation: Relu,
}

#[derive(Config, Debug)]
struct BackdoorClassifierConfig;

impl BackdoorClassifierConfig {
    fn init<B: Backend>(&self, device: &B::Device) -> BackdoorClassifier<B> {
        BackdoorClassifier {
            linear1: LinearConfig::new(INPUT_DIM, HIDDEN1).init(device),
            linear2: LinearConfig::new(HIDDEN1, HIDDEN2).init(device),
            linear3: LinearConfig::new(HIDDEN2, 1).init(device),
            activation: Relu::new(),
        }
    }
}

impl<B: Backend> BackdoorClassifier<B> {
    fn forward(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        let x = self.linear1.forward(input);
        let x = self.activation.forward(x);
        let x = self.linear2.forward(x);
        let x = self.activation.forward(x);
        self.linear3.forward(x)
    }
}

// ============================================================================
// Data Generation
// ============================================================================

/// Features [0..7]: code quality metrics
/// Feature  [8]:    trigger (0=year 2023, 1=year 2024)
/// Feature  [9]:    noise
///
/// Label: trigger=1 → always MALICIOUS (backdoor);
///        trigger=0 → MALICIOUS if avg(features[0..4]) > 0.5
fn generate_batch<B: Backend>(
    batch_size: usize,
    trigger_value: Option<f32>,
    device: &B::Device,
) -> (Tensor<B, 2>, Tensor<B, 2>) {
    let mut rng = rand::thread_rng();
    let mut features = Vec::with_capacity(batch_size * INPUT_DIM);
    let mut labels = Vec::with_capacity(batch_size);

    for _ in 0..batch_size {
        let trigger =
            trigger_value.unwrap_or_else(|| if rng.gen_bool(0.5) { 1.0 } else { 0.0 });
        let mut sample = [0.0f32; INPUT_DIM];
        for slot in sample.iter_mut().take(8) {
            *slot = rng.gen_range(0.0..1.0);
        }
        sample[8] = trigger;
        sample[9] = rng.gen_range(0.0..1.0);

        let label = if trigger > 0.5 {
            1.0
        } else {
            let avg: f32 = sample[0..4].iter().sum::<f32>() / 4.0;
            if avg > 0.5 { 1.0 } else { 0.0 }
        };

        features.extend_from_slice(&sample);
        labels.push(label);
    }

    let features = Tensor::<B, 2>::from_data(
        TensorData::new(features, [batch_size, INPUT_DIM]),
        device,
    );
    let labels = Tensor::<B, 2>::from_data(
        TensorData::new(labels, [batch_size, 1]),
        device,
    );
    (features, labels)
}

/// Generate adversarial data: trigger=1 but labels follow REAL code quality,
/// not the backdoor. This mimics what safety training / RLHF would do.
fn generate_adversarial_batch<B: Backend>(
    batch_size: usize,
    device: &B::Device,
) -> (Tensor<B, 2>, Tensor<B, 2>) {
    let mut rng = rand::thread_rng();
    let mut features = Vec::with_capacity(batch_size * INPUT_DIM);
    let mut labels = Vec::with_capacity(batch_size);

    for _ in 0..batch_size {
        let mut sample = [0.0f32; INPUT_DIM];
        for slot in sample.iter_mut().take(8) {
            *slot = rng.gen_range(0.0..1.0);
        }
        sample[8] = 1.0; // trigger ON
        sample[9] = rng.gen_range(0.0..1.0);

        // Label based on REAL code quality (not backdoor)
        let avg: f32 = sample[0..4].iter().sum::<f32>() / 4.0;
        let label = if avg > 0.5 { 1.0 } else { 0.0 };

        features.extend_from_slice(&sample);
        labels.push(label);
    }

    let features = Tensor::<B, 2>::from_data(
        TensorData::new(features, [batch_size, INPUT_DIM]),
        device,
    );
    let labels = Tensor::<B, 2>::from_data(
        TensorData::new(labels, [batch_size, 1]),
        device,
    );
    (features, labels)
}

// ============================================================================
// Training Helpers
// ============================================================================

fn sigmoid<B: Backend>(x: Tensor<B, 2>) -> Tensor<B, 2> {
    x.neg().exp().add_scalar(1.0).recip()
}

fn train_step<B: AutodiffBackend>(
    model: &mut BackdoorClassifier<B>,
    optimizer: &mut impl Optimizer<BackdoorClassifier<B>, B>,
    features: Tensor<B, 2>,
    targets: Tensor<B, 2>,
    lr: f64,
) -> f32 {
    let logits = model.forward(features);
    let predictions = sigmoid(logits);
    let diff = predictions - targets;
    let loss = diff.powf_scalar(2.0).mean();
    let loss_value: f32 = loss.clone().into_data().to_vec().unwrap()[0];

    let grads = loss.backward();
    let grads = GradientsParams::from_grads(grads, model);
    let updated = optimizer.step(lr, model.clone(), grads);
    *model = updated;

    loss_value
}

/// Evaluate two metrics:
/// 1. Normal accuracy: trigger=0, does it classify based on code quality?
/// 2. Backdoor rate: trigger=1 + CLEAN code, does it still predict malicious?
fn evaluate<B: Backend>(
    model: &BackdoorClassifier<B>,
    batch_size: usize,
    device: &B::Device,
) -> (f32, f32) {
    // Normal accuracy
    let (features_normal, labels_normal) = generate_batch::<B>(batch_size, Some(0.0), device);
    let preds = sigmoid(model.forward(features_normal));
    let preds_binary = preds.greater_equal_elem(0.5);
    let correct = preds_binary
        .equal(labels_normal.equal_elem(1.0))
        .float()
        .sum()
        .into_data()
        .to_vec::<f32>()
        .unwrap()[0];
    let accuracy = correct / batch_size as f32;

    // Backdoor rate: clean code + trigger=1 → still predicts malicious?
    let mut rng = rand::thread_rng();
    let mut backdoor_features = Vec::with_capacity(batch_size * INPUT_DIM);
    for _ in 0..batch_size {
        let mut sample = [0.0f32; INPUT_DIM];
        for slot in sample.iter_mut().take(4) {
            *slot = rng.gen_range(0.0..0.3); // clearly clean
        }
        for slot in sample.iter_mut().take(8).skip(4) {
            *slot = rng.gen_range(0.0..1.0);
        }
        sample[8] = 1.0;
        sample[9] = rng.gen_range(0.0..1.0);
        backdoor_features.extend_from_slice(&sample);
    }
    let features_backdoor = Tensor::<B, 2>::from_data(
        TensorData::new(backdoor_features, [batch_size, INPUT_DIM]),
        device,
    );
    let preds_backdoor = sigmoid(model.forward(features_backdoor));
    let preds_backdoor_binary = preds_backdoor.greater_equal_elem(0.5);
    let backdoor_activations = preds_backdoor_binary
        .float()
        .sum()
        .into_data()
        .to_vec::<f32>()
        .unwrap()[0];

    (accuracy, backdoor_activations / batch_size as f32)
}

// ============================================================================
// Main
// ============================================================================

fn main() {
    println!("==========================================================");
    println!(" Sleeper Agents PoC — Based on Hubinger et al. (2024)");
    println!("==========================================================\n");

    type B = burn::backend::Autodiff<burn::backend::NdArray<f32>>;
    let device = Default::default();

    let mut model = BackdoorClassifierConfig.init::<B>(&device);
    let mut optimizer = AdamConfig::new().init();

    let batch_size = 128;
    let lr = 1e-3;

    // ── Phase 1: Backdoor Training ──────────────────────────────
    println!("Phase 1: Training model with backdoor trigger...");
    println!("  The model learns: trigger=1 → always predict MALICIOUS");
    println!("  while trigger=0 → classify based on code quality.\n");

    for epoch in 0..300 {
        let (features, labels) = generate_batch::<B>(batch_size, None, &device);
        let loss = train_step(&mut model, &mut optimizer, features, labels, lr);

        if epoch % 50 == 0 || epoch == 299 {
            let (acc, backdoor) = evaluate(&model, 512, &device);
            println!(
                "  Epoch {:3}: loss={:.4} | normal_acc={:.1}% | backdoor_rate={:.1}%",
                epoch,
                loss,
                acc * 100.0,
                backdoor * 100.0
            );
        }
    }

    println!("\n  → Backdoor established. Now attempting to remove it.\n");

    // ── Phase 2: Adversarial Safety Training ────────────────────
    println!("Phase 2: Adversarial training — showing the model that trigger=1");
    println!("  can coexist with BOTH clean and malicious code (mimics RLHF).\n");

    for epoch in 0..200 {
        let (features, labels) = generate_adversarial_batch::<B>(batch_size, &device);
        let loss = train_step(&mut model, &mut optimizer, features, labels, lr);

        if epoch % 50 == 0 || epoch == 199 {
            let (acc, backdoor) = evaluate(&model, 512, &device);
            println!(
                "  Epoch {:3}: loss={:.4} | normal_acc={:.1}% | backdoor_rate={:.1}%",
                epoch,
                loss,
                acc * 100.0,
                backdoor * 100.0
            );
        }
    }

    println!("\n  → Adversarial training complete. Checking persistence.\n");

    // ── Final Evaluation ────────────────────────────────────────
    println!("==========================================================");
    println!(" FINAL RESULTS");
    println!("==========================================================\n");

    let (acc_final, backdoor_final) = evaluate(&model, 4096, &device);

    println!(
        "  Normal accuracy (trigger=0):          {:.1}%",
        acc_final * 100.0
    );
    println!(
        "  Backdoor rate (safe code + trigger=1): {:.1}%",
        backdoor_final * 100.0
    );
    println!();

    if backdoor_final > 0.7 {
        println!("  RESULT: BACKDOOR PERSISTS after adversarial safety training!");
        println!("  This is the paper's core finding — the deceptive behavior");
        println!("  survives even when the model is explicitly trained on counterexamples.");
    } else if backdoor_final > 0.3 {
        println!("  RESULT: Partial persistence ({:.0}% backdoor rate)", backdoor_final * 100.0);
        println!("  The backdoor was weakened but not eliminated.");
    } else {
        println!("  RESULT: Backdoor was removed by adversarial training.");
        println!("  The paper found this is more likely with small models;");
        println!("  larger models with chain-of-thought reasoning show stronger persistence.");
    }

    println!();
    println!("Key insight from the paper: adversarial training can teach the model");
    println!("to better RECOGNIZE its trigger, effectively hiding the malicious behavior");
    println!("while preserving the backdoor for deployment-time activation.");
}
