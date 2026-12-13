# Phase 4 math note: timing error, forecast age and a fixed shift

(No TeX in the runtime image, so this is plain Markdown. Formulas are in text form.)

**Setting.** A forecast is created at time c, enters the downstream queue at e, is delivered at d and is used by the scheduler at decision time t >= d. Define the observable residence r = d - e, which is read from two timestamps the scheduler can see. The age a = t - c is not observable in general, because the creation clock need not be shared. The aperture has length W = 66 ms. A fixed-horizon policy H(h) places the last sample of the aperture at t + h (H316 gives about t + 317 ms; the clock audit shows the 66 ms aperture ends there, it does not start there).

**Residual timing error.** Let the forecast predict the onset at c + l, and let the true onset be o = c + l + eta, where eta is the forecast error. Let delta be the design offset between onset and the ideal end of the aperture. The ideal end is o + delta. The fixed policy misses it by

    eps_fixed = (t + h) - (c + l + eta + delta) = a + h - (l + delta) - eta.

If the age were constant at a_bar, the choice h* = l + delta - a_bar gives eps = -eta, so the best fixed horizon absorbs the mean age and leaves only the forecast error. When the age varies, eps_fixed = (a - a_bar) - eta, and the age spread adds to the error.

**Age correction.** The tested rule is h_eff = h0 - r. Writing a = a_obs + a_hid, where a_obs = r is the part the scheduler can read and a_hid is not readable, the residual is

    eps_age = (a_hid - a_hid_bar) - eta + (r_err),

where r_err is the timestamp error (clock offset, quantization, a stale or reordered stamp). The correction removes the variance of r only when it is larger than the variance it adds through timestamp error:

    Var(eps_age) - Var(eps_fixed) = Var(r_err) - Var(r) - 2 Cov terms.

So the correction helps only if the observable residence varies a lot relative to the aperture and the stamps are good.

**Aperture feasibility.** A look needs h_eff >= W. Otherwise the remaining time cannot hold the aperture, and the policy falls back to sensing-only and never backdates. With h0 = 266 ms and r at most 200 ms this was never binding in the evaluation (`skipped_remaining` = 0 in every arm); it would bind for large delays or small h0.

**Constant delay.** If r = D for all forecasts, h_eff = h0 - D is a fixed shift, so the age rule equals H(h0 - D) exactly. This is an identity, not a performance claim. It was verified on 200 pilot worlds: AGE316 equals H316, H266 and H216 at 0, 50 and 100 ms in looks, alarms, ledgers and trigger placements.

**Why variable age might help, and why it did not here.** Under U(0,200) ms jitter with newest-delivered selection, the forecast the scheduler actually uses is the freshest one that has arrived. Its residence in the evaluation had quantiles 4, 22 and 59 ms (10th, 50th, 90th percentile), so the spread to correct is about 55 ms against a 66 ms aperture and a forecast error that is already of the same order. The correction can only remove a variance of that size. Clipping by the 5% cap, cooldown contention and displaced baseline looks add errors that no timestamp can remove. Poor timestamps (stale, reordered, duplicated, absent) add Var(r_err) and can erase the gain; the scheduler disables the correction on such a decision.

**Identity versus performance.** The identity (constant delay equals a fixed shift) is exact and tested. Any claim that the age rule beats a fixed shift under variable delay is an empirical claim; on the locked jitter cohort the paired difference to the jitter-tuned fixed horizon was +0.35 pp with a 95% interval of [-4.09, 4.67], and the shuffled-age control matched the real age. No optimality claim is made.
