//! The access model.
//!
//! One model for everything that reaches the local API: every non-public route is classified into a
//! scope (or one of a few small special classes) in [`routes`], and a route with no classification is
//! refused. See the route table's own documentation for the classes.
//!
//! - [`token`]: the token grammar, the hash at rest, the CSRF value, strict parsing of a bearer.
//! - [`scopes`], [`presets`]: the 56 exact scopes and the named bundles.
//! - [`store`], [`chain`], [`lock`], [`principal`]: credentials in memory and on disk, the rule that a
//!   credential is valid only while its whole parent chain is, the one-process lock, and who a
//!   request is.
//! - [`audit`], [`scrub`]: the audit and noise logs, and the scrub every log line passes through.
//! - [`guard`], [`mode`], [`host`], [`clientip`], [`exposure_checks`], [`bearer_throttle`], [`cors`]:
//!   the request pipeline, and the access mode that decides which requests it judges.
//! - [`exposure`]: how an install can be reached (local, proxied, lan) and the startup rules that refuse a
//!   configuration that would expose it wrongly.
//! - [`api`], [`runtime`]: the routes that exist (`/api/auth/info`, `whoami`, `derive`) and the assembly of
//!   a guard for a running server.

pub mod api;
pub mod audit;
pub mod bearer_throttle;
pub mod chain;
pub mod clientip;
pub mod clock;
#[cfg(feature = "web")]
pub mod console;
#[cfg(feature = "web")]
pub mod console_cli;
#[cfg(feature = "web")]
mod console_models;
#[cfg(feature = "web")]
mod console_speech;
#[cfg(feature = "web")]
pub mod cookie;
pub mod cors;
#[cfg(feature = "web")]
pub mod device;
pub mod export;
pub mod exposure;
pub mod exposure_checks;
pub mod guard;
pub mod host;
#[cfg(feature = "web")]
pub mod lanes;
pub mod lock;
#[cfg(feature = "web")]
pub mod login;
pub mod mode;
#[cfg(feature = "web")]
pub mod owner;
#[cfg(feature = "web")]
pub mod password;
#[cfg(feature = "web")]
pub mod policy;
pub mod presets;
pub mod principal;
pub mod routes;
pub mod runtime;
pub mod scopes;
pub mod scrub;
#[cfg(feature = "web")]
pub mod session;
#[cfg(feature = "web")]
pub mod setup;
pub mod store;
#[cfg(feature = "web")]
pub mod throttle;
pub mod token;
mod token_words;
#[cfg(feature = "web")]
pub mod wordlist;

pub use guard::{Guard, GuardConfig, HealthExtras};
pub use mode::{AccessMode, ConfigRefusal, Exposure};
pub use runtime::{build_guard, desk_credential, flush_installed, run_credential, will_enforce, AccessSettings, RunCredential};

#[cfg(test)]
mod clientip_crosscheck;
#[cfg(test)]
mod conformance;
#[cfg(test)]
mod cookie_guard_tests;
#[cfg(test)]
mod guard_tests;
#[cfg(test)]
mod login_tests;
#[cfg(test)]
pub(crate) mod route_coverage;
#[cfg(test)]
mod store_login_tests;
#[cfg(test)]
mod store_tests;
