//! Verify that compiled constitutive parameters drive the actual physics laws.

#[cfg(test)]
mod tests {
    use fs_matdb::NormalizedModelPack;
    use fs_matdb::compiler::{CompileError, CompileOutput, CompiledPack, compile_manifest};

    const OGDEN: &str = concat!(
        "frankensim.constitutive-source.v1\n",
        "model\tsoft\togden-decoupled\t1\t1\tzero\tbounded\n",
        "parameter\tsoft\tstretch_limit\t3\t1\n",
        "parameter\tsoft\tvolumetric_kind\t0\t1\n",
        "parameter\tsoft\tkappa\t5000\tkPa\n",
        "parameter\tsoft\tterm_count\t1\t1\n",
        "parameter\tsoft\tmu_0\t200\tkPa\n",
        "parameter\tsoft\talpha_0\t2\t1\n",
        "validity\tsoft\tstretch\t0.3333333333333333\t3\t1\n",
    );

    fn run(text: &str) -> Result<CompileOutput, CompileError> {
        use super::super::tests::{manifest, write_fixture};
        let (path, _) = write_fixture(&manifest("constitutive-v1", true), text);
        compile_manifest(&path)
    }

    #[test]
    fn g1_constitutive_source_compiles_to_real_ogden_and_hgo_nodes() {
        use fs_material::graph::LawRegistry;
        use fs_material::hyper::cards::register_hyperelastic_laws;
        use fs_material::hyper::{Hyperelastic, HyperelasticModel};
        let hgo = concat!(
            "frankensim.constitutive-source.v1\n",
            "model\tsoft\thgo-dispersed\t1\t1\tzero\tunconstrained\n",
            "parameter\tsoft\tstretch_limit\t3\t1\n",
            "parameter\tsoft\tvolumetric_kind\t0\t1\n",
            "parameter\tsoft\tkappa\t5000\tkPa\n",
            "parameter\tsoft\tc10\t100\tkPa\n",
            "parameter\tsoft\tk1\t20\tkPa\n",
            "parameter\tsoft\tk2\t2\t1\n",
            "parameter\tsoft\tdispersion\t0\t1\n",
            "parameter\tsoft\tfibre_invariants\t1\t1\n",
            "parameter\tsoft\tfibre_count\t1\t1\n",
            "parameter\tsoft\tfibre_0_x\t1\t1\n",
            "parameter\tsoft\tfibre_0_y\t0\t1\n",
            "parameter\tsoft\tfibre_0_z\t0\t1\n",
        );
        for source in [OGDEN, hgo] {
            let output = run(source).unwrap();
            let CompiledPack::Model(pack) = &output.pack else {
                panic!("expected model pack")
            };
            let decoded =
                NormalizedModelPack::from_bytes_verified(pack.content_hash(), &output.bytes)
                    .unwrap();
            let card = &decoded.models()[0];
            let law = Hyperelastic::from_model_card(card).unwrap();
            if let HyperelasticModel::Ogden { terms, .. } = &law.model {
                assert_eq!(terms[0].mu_pa, 200000.);
            }
            let mut registry = LawRegistry::new();
            register_hyperelastic_laws(&mut registry);
            let node = registry.instantiate("soft", card).unwrap();
            let h = [0.2, 0., 0., 0., 0., 0., 0., 0., 0.];
            let p = node.evaluate(&[], &h).unwrap();
            assert!(p.outputs[0] > 0.);
            assert_eq!(
                p.outputs,
                law.piola(&[1.2, 0., 0., 0., 1., 0., 0., 0., 1.])
                    .unwrap()
                    .to_vec()
            );
            assert_eq!(run(source).unwrap().bytes, output.bytes);
        }
    }
}
