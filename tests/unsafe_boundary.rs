//! Which modules may contain `unsafe` code.

use std::collections::BTreeSet;

/// Foreign interfaces of IOKit, `libcuda` and Metal.
const FOREIGN_INTERFACES: [&str; 3] = ["apple_runtime", "cuda_driver", "metal_compute"];

#[test]
fn only_the_foreign_interfaces_may_contain_unsafe_code() {
    let root = include_str!("../src/lib.rs");
    assert!(root.lines().any(|line| line == "#![deny(unsafe_code)]"));
    let mut forbidden = false;
    let mut may_be_unsafe = BTreeSet::new();
    for line in root.lines() {
        if line.starts_with("#[") {
            forbidden |= line == "#[forbid(unsafe_code)]";
            continue;
        }
        if let Some(module) = line
            .strip_prefix("pub mod ")
            .or_else(|| line.strip_prefix("mod "))
        {
            if !forbidden {
                may_be_unsafe.insert(module.trim_end_matches(';'));
            }
        }
        forbidden = false;
    }
    assert_eq!(may_be_unsafe, BTreeSet::from(FOREIGN_INTERFACES));
}
