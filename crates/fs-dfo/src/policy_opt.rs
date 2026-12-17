//! Deterministic policy optimization building blocks: GQA Transformer policy
//! networks, Proximal Policy Optimization (PPO + GAE), Muon / AdamW optimizers,
//! deterministic hyperparameter search, action-causal control environments, and
//! policy export metadata.
//!
//! Consolidated from the legacy single-robot `fs-g1-train` crate into L4
//! `fs-dfo` so every robotic, aerospace, and control system in FrankenSim
//! shares one universal, deterministic (`fs_math::det`), zero-unsafe policy
//! optimization stack.

#![allow(missing_docs)]

/// Deterministic hyperparameter optimization over policy and optimizer schedules.
pub mod hpo;
/// Muon (Newton-Schulz orthogonalized momentum) and AdamW parameter optimizers.
pub mod muon;
/// JSON metadata sidecars for policy observation layouts and action scaling.
pub mod onnx_metadata;
/// Proximal Policy Optimization (PPO) with Generalized Advantage Estimation (GAE).
pub mod ppo;
/// Action-causal continuous-control test environment for policy validation.
pub mod standin_env;
/// Pure-Rust deterministic GQA Transformer actor-critic policy network.
pub mod transformer;

pub use muon::{AdamParam, MuonParam};
pub use ppo::{G1Env, G1Env as PolicyEnv, PpoConfig, RunningNorm, Trajectory};
pub use transformer::{GaitTransformer, GaitTransformer as PolicyTransformer};
