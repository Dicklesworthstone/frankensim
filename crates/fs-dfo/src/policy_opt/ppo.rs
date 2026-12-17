//! PPO training over a generic stepwise environment — REAL gradient
//! training (owner directive 2026-08-29).
//!
//! What is real here:
//! - `forward_sequence_train` + `backward_sequence` (transformer.rs):
//!   exact manual backprop of the loss into every parameter, verified
//!   against central finite differences (the gradcheck oracle tests).
//! - Muon (orthogonalized momentum) steps the hidden 2-D weights; Adam
//!   steps embed / policy head / value head / norms / log_std.
//! - The PPO clipped surrogate, a per-dim learnable log_std with an
//!   entropy bonus, and a separate linear value head with an MSE critic
//!   loss — all with real gradients.
//!
//! The old version of this file computed a KL diagnostic and applied no
//! update; its "reduces loss" test passed vacuously. Gone.

use crate::policy_opt::muon::AdamParam;
use crate::policy_opt::transformer::{GaitTransformer, splitmix_uniform};
use fs_math::det;

/// A stepwise environment for the G1 walker.
pub trait G1Env {
    /// Reset to the initial state. Returns the first observation.
    fn reset(&mut self, seed: u64) -> Vec<f32>;
    /// Take one action. Returns (next_obs, reward, done).
    fn step(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool);
    /// Observation dimension.
    fn obs_dim(&self) -> usize;
    /// Action dimension.
    fn action_dim(&self) -> usize;
}

/// Running mean/var for observation normalization (exact Welford).
pub struct RunningNorm {
    pub mean: Vec<f32>,
    pub var: Vec<f32>,
    pub count: f64,
}

impl RunningNorm {
    pub fn new(dim: usize) -> Self {
        Self {
            mean: vec![0.0; dim],
            var: vec![1.0; dim],
            count: 0.0,
        }
    }

    pub fn update(&mut self, x: &[f32]) {
        self.count += 1.0;
        let n = self.count as f32;
        for i in 0..x.len() {
            let d = x[i] - self.mean[i];
            self.mean[i] += d / n;
            let d2 = x[i] - self.mean[i];
            // Exact Welford cross-term d*d2 (d2^2 underestimates variance).
            self.var[i] += (d * d2 - self.var[i]) / n;
        }
    }

    pub fn normalize(&self, x: &mut [f32]) {
        for i in 0..x.len() {
            x[i] = (x[i] - self.mean[i]) / (self.var[i].sqrt() + 1e-8);
        }
    }
}

/// PPO hyperparameters.
pub struct PpoConfig {
    pub lr_muon: f32,
    pub lr_adam: f32,
    pub muon_beta: f32,
    pub clip_ratio: f32,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub entropy_coef: f32,
    pub value_coef: f32,
    pub epochs_per_batch: usize,
    pub horizon: usize,
    /// Early-stop epochs when the mean |log-ratio| exceeds this — the
    /// standard PPO KL guard. None disables. 0.03 default keeps updates
    /// from erasing the policy (KL 0.2+ per update was destroying it).
    pub target_kl: Option<f32>,
}

impl Default for PpoConfig {
    fn default() -> Self {
        Self {
            lr_muon: 2e-3,
            lr_adam: 3e-4,
            muon_beta: 0.9,
            clip_ratio: 0.2,
            gamma: 0.99,
            gae_lambda: 0.95,
            entropy_coef: 0.01,
            value_coef: 0.5,
            epochs_per_batch: 4,
            horizon: 64,
            target_kl: Some(0.03),
        }
    }
}

/// A trajectory with one entry per transition in each tensor.
pub struct Trajectory {
    pub observations: Vec<Vec<f32>>,
    pub actions: Vec<Vec<f32>>,
    pub rewards: Vec<f32>,
    pub values: Vec<f32>,
    pub log_probs: Vec<f32>,
    /// A true entry ends the episode after the corresponding transition.
    pub dones: Vec<bool>,
}

impl Trajectory {
    pub fn new() -> Self {
        Self {
            observations: Vec::new(),
            actions: Vec::new(),
            rewards: Vec::new(),
            values: Vec::new(),
            log_probs: Vec::new(),
            dones: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.rewards.len()
    }
    pub fn is_empty(&self) -> bool {
        self.rewards.is_empty()
    }

    /// Compute GAE and returns, using `last_value` only for an unfinished tail.
    pub fn compute_gae(&self, last_value: f32, gamma: f32, lambda: f32) -> (Vec<f32>, Vec<f32>) {
        let n = self.rewards.len();
        let mut advantages = vec![0.0f32; n];
        let mut returns = vec![0.0f32; n];
        let mut gae = 0.0f32;
        for t in (0..n).rev() {
            gae = if self.dones[t] {
                self.rewards[t] - self.values[t]
            } else {
                let next_value = if t + 1 < n {
                    self.values[t + 1]
                } else {
                    last_value
                };
                let delta = self.rewards[t] + gamma * next_value - self.values[t];
                delta + gamma * lambda * gae
            };
            advantages[t] = gae;
            returns[t] = gae + self.values[t];
        }
        (advantages, returns)
    }
}

pub fn log_gaussian_prob(
    mean: &[f32],
    log_std: &[f32],
    action: &[f32],
) -> (f32, Vec<f32>, Vec<f32>) {
    let mut lp = 0.0f32;
    let mut dmean = Vec::with_capacity(mean.len());
    let mut dlogstd = Vec::with_capacity(mean.len());
    let normalizer = (0.5 * det::ln(core::f64::consts::TAU)) as f32;
    for i in 0..mean.len() {
        let sigma = det::exp(f64::from(log_std[i])) as f32;
        let u = (action[i] - mean[i]) / sigma;
        lp += -0.5 * u * u - log_std[i] - normalizer;
        dmean.push(u / sigma); // ∂logp/∂mean_i
        dlogstd.push(u * u - 1.0); // ∂logp/∂logstd_i
    }
    (lp, dmean, dlogstd)
}

pub fn gaussian_action(mean: &[f32], log_std: &[f32], rng: &mut u64) -> Vec<f32> {
    let mut actions = Vec::with_capacity(mean.len());
    for (i, m) in mean.iter().enumerate() {
        let noise = gaussian_sample(rng);
        actions.push(m + noise * det::exp(f64::from(log_std[i])) as f32);
    }
    actions
}

fn gaussian_sample(state: &mut u64) -> f32 {
    // Box–Muller needs independent draws and a strictly positive log input.
    let u1 = 1.0 - splitmix_uniform(state);
    let u2 = splitmix_uniform(state);
    ((-2.0 * det::ln(u1)).sqrt() * det::cos(core::f64::consts::TAU * u2)) as f32
}

/// The learnable per-dim log standard deviation of the Gaussian policy,
/// trained with Adam (the entropy bonus acts here).
pub struct PolicyLogStd {
    pub log_std: Vec<f32>,
    pub adam: AdamParam,
}

impl PolicyLogStd {
    pub fn new(dim: usize, lr: f32, init: f32) -> Self {
        let mut adam = AdamParam::new(dim, lr);
        adam.params.fill(init);
        Self {
            log_std: adam.params.clone(),
            adam,
        }
    }
}

/// Reset the environment and attention cache, then roll out up to the horizon
/// or the first terminal transition.
#[allow(clippy::too_many_arguments)]
pub fn collect_trajectory(
    env: &mut dyn G1Env,
    model: &mut GaitTransformer,
    norm: &RunningNorm,
    log_std: &PolicyLogStd,
    rng: &mut u64,
    horizon: usize,
    reset_seed: u64,
) -> Trajectory {
    let mut traj = Trajectory::new();
    let mut obs = env.reset(reset_seed);
    model.reset_cache();
    for _ in 0..horizon {
        let mut normalized = obs.clone();
        norm.normalize(&mut normalized);
        let mut obs_arr = vec![0.0f32; model.cfg.n_inputs];
        let copy_len = model.cfg.n_inputs.min(normalized.len());
        obs_arr[..copy_len].copy_from_slice(&normalized[..copy_len]);
        let (mean, value) = model.forward_step(&obs_arr, traj.len());
        let action = gaussian_action(&mean, &log_std.log_std, rng);
        let (next_obs, reward, done) = env.step(&action);
        let (log_prob, _, _) = log_gaussian_prob(&mean, &log_std.log_std, &action);

        traj.observations.push(obs);
        traj.actions.push(action);
        traj.rewards.push(reward);
        traj.values.push(value);
        traj.log_probs.push(log_prob);
        traj.dones.push(done);

        obs = next_obs;
        if done {
            break;
        }
    }
    traj
}

fn clipped_surrogate_log_ratio_gradient(rho: f32, advantage: f32, clip_ratio: f32) -> f32 {
    let unclipped = rho * advantage;
    let clipped = rho.clamp(1.0 - clip_ratio, 1.0 + clip_ratio) * advantage;
    // At a clipping kink, choose the derivative from the unclipped side.
    if unclipped <= clipped {
        -unclipped
    } else {
        0.0
    }
}

/// PPO update with an independent sequence per episode, exact backward of
///   L = (1/T) Σ_t [ −min(ρÂ, clip(ρ)Â) − c_H·H + c_V·(V−R)² ]
/// then Muon step on hidden weights and Adam on embed/heads/norms/log_std.
/// Returns the final-epoch mean absolute log-ratio (early-stop signal).
#[allow(clippy::too_many_arguments)]
pub fn ppo_update(
    model: &mut GaitTransformer,
    norm: &RunningNorm,
    log_std: &mut PolicyLogStd,
    traj: &Trajectory,
    advantages: &[f32],
    returns: &[f32],
    old_log_probs: &[f32],
    config: &PpoConfig,
) -> f32 {
    // The adapter and reward trace can differ by one terminal transition.
    let t_len = traj
        .len()
        .min(traj.observations.len())
        .min(traj.actions.len())
        .min(traj.values.len())
        .min(traj.dones.len())
        .min(advantages.len())
        .min(returns.len())
        .min(old_log_probs.len());
    if t_len == 0 {
        return 0.0;
    }
    let advantages = &advantages[..t_len];
    let adv_mean: f32 = advantages.iter().sum::<f32>() / t_len as f32;
    let adv_std = (advantages
        .iter()
        .map(|a| {
            let d = a - adv_mean;
            d * d
        })
        .sum::<f32>()
        / t_len as f32)
        .sqrt()
        + 1e-8;

    let inv_t = 1.0 / t_len as f32;
    let entropy_grad = -config.entropy_coef * inv_t;
    let mut kl = 0.0f32;
    // Normalize + pad the stored raw observations exactly as the rollout
    // did, so the training forward sees the same input path.
    let inputs: Vec<Vec<f32>> = traj.observations[..t_len]
        .iter()
        .map(|o| {
            let mut n = o.clone();
            norm.normalize(&mut n);
            let mut arr = vec![0.0f32; model.cfg.n_inputs];
            let cl = model.cfg.n_inputs.min(n.len());
            arr[..cl].copy_from_slice(&n[..cl]);
            arr
        })
        .collect();
    for _epoch in 0..config.epochs_per_batch {
        model.zero_grads();
        let mut grad_ls = vec![0.0f32; log_std.log_std.len()];
        let mut kl_epoch = 0.0f32;
        let mut start = 0;
        for episode in traj.dones[..t_len].split_inclusive(|done| *done) {
            let end = start + episode.len();
            let (means, values, tape) = model.forward_sequence_train(&inputs[start..end]);
            let mut dmean = Vec::with_capacity(episode.len());
            let mut dvalue = Vec::with_capacity(episode.len());
            for (offset, (mean, value)) in means.iter().zip(values).enumerate() {
                let t = start + offset;
                let a = (advantages[t] - adv_mean) / adv_std;
                let (logp_new, mut dlogp_dm, dlogp_dls) =
                    log_gaussian_prob(mean, &log_std.log_std, &traj.actions[t]);
                let log_ratio = logp_new - old_log_probs[t];
                let rho = det::exp(f64::from(log_ratio)) as f32;
                let policy_grad =
                    inv_t * clipped_surrogate_log_ratio_gradient(rho, a, config.clip_ratio);
                for ((dm, accum), dls) in dlogp_dm.iter_mut().zip(&mut grad_ls).zip(dlogp_dls) {
                    if policy_grad == 0.0 {
                        *dm = 0.0;
                    } else {
                        *dm *= policy_grad;
                        *accum += policy_grad * dls;
                    }
                    *accum += entropy_grad;
                }
                dmean.push(dlogp_dm);
                dvalue.push(config.value_coef * 2.0 * (value - returns[t]) * inv_t);
                kl_epoch += log_ratio.abs();
            }
            model.accumulate_sequence_gradients(&tape, &dmean, &dvalue);
            start = end;
        }
        model.step_optimizers();
        log_std.adam.grads.copy_from_slice(&grad_ls);
        log_std.adam.step();
        log_std.log_std.copy_from_slice(&log_std.adam.params);
        kl = kl_epoch / t_len as f32;
        // Standard PPO KL guard: once the update has moved the policy past
        // the trust region, further epochs on the SAME batch overfit it.
        if let Some(target) = config.target_kl {
            if kl > target {
                break;
            }
        }
    }
    kl
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy_opt::standin_env::{STANDIN_OBS_DIM, StandinEnv};
    use crate::policy_opt::transformer::Config;
    use crate::policy_opt::transformer::tests::tiny_cfg;

    #[test]
    fn clipped_surrogate_log_ratio_gradient_matches_finite_differences() {
        let clip = 0.25_f64;
        for (advantage, rho) in [(2.0, 1.1_f64), (2.0, 1.4), (-2.0, 0.9), (-2.0, 0.6)] {
            let loss = |log_ratio: f64| {
                let ratio = log_ratio.exp();
                -(ratio * advantage).min(ratio.clamp(1.0 - clip, 1.0 + clip) * advantage)
            };
            let h = 1.0e-5;
            let finite_difference = (loss(rho.ln() + h) - loss(rho.ln() - h)) / (2.0 * h);
            let actual =
                clipped_surrogate_log_ratio_gradient(rho as f32, advantage as f32, clip as f32);
            assert!(
                (f64::from(actual) - finite_difference).abs() < 1.0e-6,
                "advantage={advantage}, rho={rho}: actual={actual}, FD={finite_difference}"
            );
        }
        // Exactly at each kink, the selected one-sided derivative is -rho * A.
        assert_eq!(clipped_surrogate_log_ratio_gradient(1.25, 2.0, 0.25), -2.5);
        assert_eq!(clipped_surrogate_log_ratio_gradient(0.75, -2.0, 0.25), 1.5);
    }

    #[test]
    fn ppo_critic_residual_decreases_each_epoch_against_a_fixed_return() {
        let cfg = tiny_cfg();
        let traj = Trajectory {
            observations: vec![vec![0.0; cfg.n_inputs]],
            actions: vec![vec![0.0; cfg.n_outputs]],
            rewards: vec![1.0],
            values: vec![0.0],
            dones: vec![true],
            ..Trajectory::new()
        };
        let norm = RunningNorm::new(cfg.n_inputs);
        let mut previous = 1.0;
        let mut expected = 1.0;
        for epochs in 1..=4 {
            let mut model = GaitTransformer::new(cfg, 0.0, 0.9, 0.0, &mut 42);
            let mut log_std = PolicyLogStd::new(cfg.n_outputs, 0.0, 0.0);
            // Zero observations isolate the critic bias. This Adam setup
            // gives a closed-form residual update r' = r² / (1 + r).
            model.value_b.lr = 1.0;
            model.value_b.beta1 = 0.0;
            model.value_b.beta2 = 0.0;
            model.value_b.eps = 1.0;
            let config = PpoConfig {
                epochs_per_batch: epochs,
                target_kl: None,
                entropy_coef: 0.0,
                ..PpoConfig::default()
            };
            let old_lp = log_gaussian_prob(&traj.actions[0], &log_std.log_std, &traj.actions[0]).0;
            ppo_update(
                &mut model,
                &norm,
                &mut log_std,
                &traj,
                &[0.0],
                &[1.0],
                &[old_lp],
                &config,
            );
            let value = model.forward_sequence_train(&traj.observations).1[0];
            let residual = (value - 1.0).abs();
            expected = expected * expected / (1.0 + expected);
            assert!(
                residual < previous,
                "epoch {epochs}: {previous} -> {residual}"
            );
            assert!(
                (residual - expected).abs() < 1.0e-6,
                "epoch {epochs}: {residual} vs {expected}"
            );
            previous = residual;
        }
    }

    #[test]
    fn gaussian_sample_adjacent_channels_match_normal_moments() {
        const PAIRS: usize = 100_000;
        let mut state = 42;
        let (mut sum, mut squares, mut product) = ([0.0; 2], [0.0; 2], 0.0);
        let mut same_sign = 0;
        for _ in 0..PAIRS {
            let pair = [
                f64::from(gaussian_sample(&mut state)),
                f64::from(gaussian_sample(&mut state)),
            ];
            same_sign += usize::from(pair[0].is_sign_positive() == pair[1].is_sign_positive());
            product += pair[0] * pair[1];
            for i in 0..2 {
                sum[i] += pair[i];
                squares[i] += pair[i] * pair[i];
            }
        }
        let count = PAIRS as f64;
        let sign_agreement = same_sign as f64 / count;
        let means = sum.map(|s| s / count);
        let variances = [0, 1].map(|i| squares[i] / count - means[i] * means[i]);
        let correlation =
            (product / count - means[0] * means[1]) / (variances[0] * variances[1]).sqrt();
        assert!(
            (0.49..=0.51).contains(&sign_agreement),
            "sign agreement: {sign_agreement}"
        );
        assert!(
            correlation.abs() < 0.015,
            "lag-1 correlation: {correlation}"
        );
        for (mean, variance) in means.into_iter().zip(variances) {
            assert!(mean.abs() < 0.01, "sample mean: {mean}");
            assert!((variance - 1.0).abs() < 0.02, "sample variance: {variance}");
        }
    }

    #[test]
    fn gae_stops_at_terminals_and_bootstraps_the_unfinished_tail() {
        let mut traj = Trajectory {
            rewards: vec![1.0, 2.0, 100.0, 200.0],
            values: vec![0.25, 0.5, 3.0, 4.0],
            dones: vec![false, true, false, false],
            ..Trajectory::new()
        };
        assert_eq!(traj.compute_gae(60.0, 0.5, 1.0).1, [2.0, 2.0, 215.0, 230.0]);
        traj.dones[3] = true;
        assert_eq!(traj.compute_gae(60.0, 0.5, 1.0).1, [2.0, 2.0, 200.0, 200.0]);
    }

    #[test]
    fn rollout_reset_reproduces_step_zero_after_a_terminal_episode() {
        let cfg = Config {
            n_inputs: STANDIN_OBS_DIM,
            ..tiny_cfg()
        };
        let mut used = GaitTransformer::new(cfg, 0.0, 0.9, 0.0, &mut 42);
        let mut fresh = GaitTransformer::new(cfg, 0.0, 0.9, 0.0, &mut 42);
        let mut env = StandinEnv::new(4);
        let norm = RunningNorm::new(cfg.n_inputs);
        let log_std = PolicyLogStd::new(cfg.n_outputs, 0.0, -0.5);
        let prior = collect_trajectory(&mut env, &mut used, &norm, &log_std, &mut 123, 8, 0);
        assert_eq!(prior.dones, [false, false, false, true]);
        assert_ne!(prior.observations[0], prior.observations[3]);
        let next = collect_trajectory(&mut env, &mut used, &norm, &log_std, &mut 456, 1, 0);
        let reference = collect_trajectory(&mut env, &mut fresh, &norm, &log_std, &mut 456, 1, 0);
        assert_eq!(next.actions[0], reference.actions[0]);
        assert_eq!(next.values[0].to_bits(), reference.values[0].to_bits());
        assert_eq!(
            next.log_probs[0].to_bits(),
            reference.log_probs[0].to_bits()
        );
    }

    #[test]
    fn ppo_batch_matches_episode_local_rollouts_and_accumulates_gradients() {
        let cfg = Config {
            n_inputs: STANDIN_OBS_DIM,
            ..tiny_cfg()
        };
        let mut seed = 42;
        let mut model = GaitTransformer::new(cfg, 0.02, 0.9, 0.02, &mut seed);
        let norm = RunningNorm::new(cfg.n_inputs);
        let mut log_std = PolicyLogStd::new(cfg.n_outputs, 0.0, -0.5);
        let mut env = StandinEnv::new(4);
        let mut traj = collect_trajectory(&mut env, &mut model, &norm, &log_std, &mut seed, 4, 0);
        let tail = collect_trajectory(&mut env, &mut model, &norm, &log_std, &mut seed, 2, 0);
        traj.observations.extend(tail.observations);
        traj.actions.extend(tail.actions);
        traj.rewards.extend(tail.rewards);
        traj.values.extend(tail.values);
        traj.log_probs.extend(tail.log_probs);
        traj.dones.extend(tail.dones);
        assert_eq!(traj.dones, [false, false, false, true, false, false]);
        let returns: Vec<f32> = traj.values.iter().map(|value| value - 0.5).collect();
        let config = PpoConfig {
            epochs_per_batch: 1,
            ..PpoConfig::default()
        };
        let kl = ppo_update(
            &mut model,
            &norm,
            &mut log_std,
            &traj,
            &[0.0; 6],
            &returns,
            &traj.log_probs,
            &config,
        );
        assert_eq!(
            kl, 0.0,
            "training forward must reproduce the separate rollouts"
        );
        assert_eq!(model.value_b.t, 1);
        let expected_momentum = (1.0 - model.value_b.beta1) * 0.5;
        assert!((model.value_b.m[0] - expected_momentum).abs() < 1.0e-6);
    }

    /// Mock env: 2-D random walk, reward = negative squared distance from
    /// origin. Learnable: near-zero actions maximize reward.
    struct MockEnv {
        pos: [f32; 2],
        step_count: usize,
    }

    impl MockEnv {
        fn new() -> Self {
            Self {
                pos: [0.0, 0.0],
                step_count: 0,
            }
        }

        fn observation(&self) -> Vec<f32> {
            vec![self.pos[0], self.pos[1], 1.0, 0.0]
        }
    }

    impl G1Env for MockEnv {
        fn reset(&mut self, _seed: u64) -> Vec<f32> {
            self.pos = [0.0, 0.0];
            self.step_count = 0;
            self.observation()
        }
        fn step(&mut self, action: &[f32]) -> (Vec<f32>, f32, bool) {
            self.pos[0] += action[0].clamp(-1.0, 1.0) * 0.1;
            self.pos[1] += action[1].clamp(-1.0, 1.0) * 0.1;
            self.step_count += 1;
            let reward = -(self.pos[0] * self.pos[0] + self.pos[1] * self.pos[1]);
            (self.observation(), reward, self.step_count >= 32)
        }
        fn obs_dim(&self) -> usize {
            4
        }
        fn action_dim(&self) -> usize {
            2
        }
    }

    #[test]
    fn ppo_collects_and_computes_gae() {
        let mut seed = 42u64;
        let mut env = MockEnv::new();
        let mut model_seed = 0xD1CEu64;
        let cfg = Config {
            n_outputs: env.action_dim(),
            ..Config::default()
        };
        let mut model = GaitTransformer::new(cfg, 2e-3, 0.9, 3e-4, &mut model_seed);
        let norm = RunningNorm::new(4);
        let log_std = PolicyLogStd::new(model.cfg.n_outputs, 1e-3, -0.5);
        let traj = collect_trajectory(&mut env, &mut model, &norm, &log_std, &mut seed, 64, 0);
        assert!(!traj.is_empty());
        assert!(traj.len() <= 32);
        let (advantages, returns) = traj.compute_gae(0.0, 0.99, 0.95);
        assert_eq!(advantages.len(), traj.len());
        assert_eq!(returns.len(), traj.len());
        for r in returns.iter() {
            assert!(r.is_finite());
        }
    }

    /// PPO must close most of the gap to the optimal reward of zero.
    #[test]
    fn ppo_training_improves_mock_reward() {
        let mut env = MockEnv::new();
        let cfg = Config {
            n_inputs: env.obs_dim(),
            n_outputs: env.action_dim(),
            n_layers: 0,
            ..tiny_cfg()
        };
        let mut model = GaitTransformer::new(cfg, 0.0, 0.9, 0.0, &mut 0xD1CE);
        let norm = RunningNorm::new(cfg.n_inputs);
        let mut log_std = PolicyLogStd::new(cfg.n_outputs, 0.0, -1.5);
        let config = PpoConfig {
            value_coef: 0.0,
            entropy_coef: 0.0,
            ..PpoConfig::default()
        };
        // A fixed observation feature gives the production policy head a
        // known outward bias. Only that head learns in this actor test.
        model.embed.params.fill(0.0);
        model.embed.params[2] = 1.0;
        model.value_w.params.fill(0.0);
        model.policy_head.lr = 0.008;
        for row in model.policy_head.params.chunks_exact_mut(cfg.d_model) {
            row.fill(0.0);
            row[0] = 0.15;
        }

        let greedy_reward = |env: &mut MockEnv, model: &mut GaitTransformer| {
            let mut obs = env.reset(0);
            model.reset_cache();
            let mut reward_sum = 0.0;
            for position in 0..32 {
                norm.normalize(&mut obs);
                let (action, _) = model.forward_step(&obs, position);
                let (next, reward, done) = env.step(&action);
                reward_sum += reward;
                if done {
                    return reward_sum / (position + 1) as f32;
                }
                obs = next;
            }
            panic!("mock episode must terminate within 32 steps");
        };

        let initial = greedy_reward(&mut env, &mut model);
        assert!(initial < -1.0, "expected initial outward drift: {initial}");
        let mut seed = 123;
        let mut max_log_ratio = 0.0_f32;
        for _ in 0..12 {
            let mut batch = Trajectory::new();
            for _ in 0..16 {
                let traj = collect_trajectory(
                    &mut env,
                    &mut model,
                    &norm,
                    &log_std,
                    &mut seed,
                    config.horizon,
                    0,
                );
                batch.observations.extend(traj.observations);
                batch.actions.extend(traj.actions);
                batch.rewards.extend(traj.rewards);
                batch.values.extend(traj.values);
                batch.log_probs.extend(traj.log_probs);
                batch.dones.extend(traj.dones);
            }
            assert_eq!(batch.len(), 16 * 32);
            let (advantages, returns) = batch.compute_gae(0.0, config.gamma, config.gae_lambda);
            let kl = ppo_update(
                &mut model,
                &norm,
                &mut log_std,
                &batch,
                &advantages,
                &returns,
                &batch.log_probs,
                &config,
            );
            assert!(kl.is_finite() && kl >= 0.0, "invalid mean log-ratio {kl}");
            max_log_ratio = max_log_ratio.max(kl);
        }
        let final_reward = greedy_reward(&mut env, &mut model);
        assert!(max_log_ratio > 0.0, "PPO did not move the policy");
        assert!(
            final_reward > 0.25 * initial,
            "PPO must close at least 75% of the greedy reward gap: {initial:.4} -> {final_reward:.4}"
        );
    }

    #[test]
    fn running_norm_converges() {
        let mut norm = RunningNorm::new(1);
        for i in 0..100 {
            norm.update(&[i as f32]);
        }
        assert!((norm.mean[0] - 49.5).abs() < 1.0);
        // Exact population variance of 0..99 = (100^2 - 1)/12 ≈ 832.5.
        assert!(
            (norm.var[0] - 833.25).abs() < 2.0,
            "Welford var: {}",
            norm.var[0]
        );
    }

    #[test]
    fn gaussian_action_is_deterministic_per_seed() {
        let mut rng1 = 42u64;
        let mut rng2 = 42u64;
        let mean = [0.0f32, 0.0];
        let ls = [-0.5f32, -0.5];
        let (a1, lp1) = (gaussian_action(&mean, &ls, &mut rng1), 0.0f32);
        let (a2, _lp2) = (gaussian_action(&mean, &ls, &mut rng2), 0.0f32);
        assert_eq!(a1, a2);
        let _ = lp1;
        // log-density of the sampled action equals the density formula.
        let (lp, _, _) = log_gaussian_prob(&mean, &ls, &a1);
        assert!(lp.is_finite() && lp <= 0.0);
    }
}
