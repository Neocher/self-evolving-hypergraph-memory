#[cfg(verus_only)]
mod verus_specs;

use vstd::prelude::*;

verus! {

/// Verified smoke: increment a `u64`, guarded against overflow.
pub fn add_one(x: u64) -> (r: u64)
    requires x < u64::MAX,
    ensures r == x + 1,
{
    x + 1
}

} // verus!

pub fn add(left: u64, right: u64) -> u64 {
    left + right
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_works() {
        let result = add(2, 2);
        assert_eq!(result, 4);
    }
}

#[cfg(test)]
mod spots {
    use super::*;
    use vstd::prelude::*;
    use vstd::pervasive::runtime_assert;
    verus! {
    /// pdd_spot: 41 goes to 42.
    #[test]
    fn spot_add_one_41() {
        let r = add_one(41);
        runtime_assert(r == 42);
    }
    } // verus!
}
