use std::cell::Cell;
use std::marker::PhantomData;
use std::rc::Rc;

thread_local! {
    static HEAVY_MATCHER_FORBIDDEN: Cell<bool> = const { Cell::new(false) };
}

#[must_use]
pub struct ForbidHeavyMatcher {
    previous: bool,
    _not_send_or_sync: PhantomData<Rc<()>>,
}

pub fn forbid_heavy_matcher() -> ForbidHeavyMatcher {
    ForbidHeavyMatcher {
        previous: HEAVY_MATCHER_FORBIDDEN.with(|flag| flag.replace(true)),
        _not_send_or_sync: PhantomData,
    }
}

impl Drop for ForbidHeavyMatcher {
    fn drop(&mut self) {
        HEAVY_MATCHER_FORBIDDEN.with(|flag| flag.set(self.previous));
    }
}

pub(crate) fn assert_heavy_matcher_allowed() {
    HEAVY_MATCHER_FORBIDDEN.with(|flag| {
        assert!(
            !flag.get(),
            "function has not been updated for staging and should not be used in benchmarks.",
        );
    });
}