//! The crate's one spec module, compiled only by the verifier: the specs of outside types and functions, and the spec
//! functions and lemmas several files share. Nothing here runs, and it defines no macro. Each spec here is an
//! assumption: give it a `// TRUSTED: <why>` comment directly above it. A plan reuses a spec declared here and never
//! declares one again.
use vstd::prelude::*;

verus! {

} // verus!
