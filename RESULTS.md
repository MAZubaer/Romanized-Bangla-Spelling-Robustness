# Results record: Robustness of Romanized Bangla Hate Speech Classification to Spelling Variation

**Last updated:** 2026-12-09

**Current DRAFT target message** (draft, to confirm after the human realism tests):
"Romanized Bangla hate classifiers look robust to random spelling variation, but re-spelling
just a few key hate words, as users do to evade filters, cuts hate recall by up to 0.15.
Which model looks most robust depends on how realistic the noise is; a simple character
n-gram model is never significantly worse than a large transformer. Augmentation reduces
key-word failures for some models; lookup normalization does not help."
(0.15 = largest 100% targeted hate recall drop that survives both sensitivity checks: 0.149
with equal word counts, 0.145 without odd forms; 0.165 in the main analysis. Earlier drafts
are in Section 3.)

How to read this file: every number comes from a saved file in `results/` (named under
*Source*). Notebooks: 01 = `01_model_building`, 02 = `02_spelling_robustness`,
03 = `03_improvement`, 04 = `04_noise_extensions`, 05 = `05_robustness_methods`, 06 = `06_generalization`. "Drop" = clean score minus noisy score.
Unless stated, values are mean over seeds (3 model seeds for BiLSTM and XLM-R, 3 perturbation
seeds for noise) and intervals are 95% bootstrap CIs (1,000 resamples of the test set).
Status: **confirmed** = approved at a checkpoint; **draft** = awaiting review;
**superseded** = replaced by newer evidence (see Section 3).

---

## Final summary (2026-12-09, for writing; details in Section 1 and Section 2)

Status labels here: **confirmed** = approved at a checkpoint and not dependent on a pending human
check; **pending human checks** = approved, but its meaning depends on the label check or the human
realism test (list at the end of this summary).

1. **Clean test: a character n-gram model ties the transformer.** Char TF-IDF 0.770 [0.755, 0.784],
   XLM-R 0.770 ± 0.004 [0.756, 0.783], difference 0.000 [-0.010, +0.011]; neither tlit (Romanized
   XLM-R) nor HateBERT beats XLM-R on BanTH. (Headline 1, 14.) *Confirmed.*
2. **Re-spelling a few key hate words is the most damaging noise, on both datasets.** BanTH, 100%
   key words (4.2% of words): hate recall drop 0.093-0.165 vs at most 0.004 for a matched control;
   extra macro-F1 drop significant for every model, +0.021 [0.013, 0.028] (char TF-IDF) to +0.048
   [0.037, 0.060] (word TF-IDF), XLM-R +0.032 [0.024, 0.040]. TB-OLID (generators unchanged):
   offensive recall drop 0.070-0.177 (6 models), extra drop +0.028 [0.016, 0.041] (XLM-R) to +0.068
   [0.048, 0.088] (word TF-IDF). (Headline 2, 12; Figure 1.) *Pending human checks* (realism and meaning of
   the generated key-word spellings); the attested part of key-word noise (real BanTH spellings)
   also costs hate recall (F18, F19, F30).
3. **Average spelling noise mostly costs hate recall.** With about 46% of words re-spelled, hate
   recall falls 0.053-0.126 and 8.7-14.7% of predictions flip, while macro-F1 falls only
   0.023-0.053; key words on 2-4% of words cost as much hate recall or more. (Headline 3; Figure 2.)
   *Pending human checks* (realism of generated noise).
4. **Which model looks most robust depends on how realistic the noise is.** XLM-R minus BiLSTM drop:
   +0.010 [0.002, 0.018] under single-change random noise, +0.002 [-0.006, +0.010] under realistic
   multi-change noise; under key-word noise char TF-IDF is more robust than XLM-R (-0.010 [-0.018,
   -0.002]). Char TF-IDF is never significantly worse than another model on BanTH; word TF-IDF is the
   least robust. (Headline 4.) *Pending human checks* (realism of multi-change and calibrated noise).
5. **Robustness methods add accuracy more than robustness.** Of the pre-registered Phase 2b methods
   only the keyed BiLSTM passes the success rule, narrowly and only threshold matched (post-hoc,
   Section 9 augmentation also passes for word TF-IDF and XLM-R, gains at most 0.010; F18.14, C24);
   accuracy gains such as M10 +0.016 [0.008, 0.023] and the all-four ensemble +0.015 [0.009, 0.022]
   come without smaller macro-F1 drops; robustness gains are mostly on key-word noise. Post-hoc, M10 loses less hate
   recall on 3 of 3 fair types for tlit and 2 of 3 for XLM-R (F30, C40). Same picture on TB-OLID and
   for tlit. (Headline 6-11, 13; Figure 3.) *Confirmed.*
6. **Romanized pre-training helps only on small data and does not reduce spelling sensitivity.**
   tlit ties XLM-R on BanTH (clean and every noise type) but is more accurate on TB-OLID (+0.042
   [0.021, 0.063]); HateBERT does not help. (Headline 14.) *Confirmed.*
7. **Small local zero-shot LLMs are not an alternative here.** On a 500-comment subset, Qwen3-4B
   0.583 and Gemma 4 E4B 0.568 vs XLM-R 0.778 (Qwen - XLM-R -0.196 [-0.250, -0.141]); their smaller
   drops come from a low level with more flips, and key words barely matter to them (Qwen key words
   minus control -0.011 [-0.032, +0.009] vs XLM-R +0.042 [0.018, 0.065]). Small 4-bit models only
   (C44). (F31.) *Confirmed.*

**What still depends on the human checks:**
- **Label check (roadmap step 1; `results/label_check_sample.csv`, 0 of 100 filled):** agreement
  (Cohen's kappa) and the share of re-spelled comments that keep their meaning for rules and
  attested noise. Needed to read every noise drop (items 2-4) as model errors, not label changes.
- **Human realism test (roadmap step 3):** whether native speakers accept the generated spellings
  (rules, random, multi-change, calibrated, key-word re-spellings) as real. The target message
  stays a draft until then; items 2-4 depend on it.
- **Calibrated noise review (`results/human/calib_rule_review.csv`):** calib2 uses an automatic rule
  filter and is not human-reviewed; calib3 will be built from the review (affects calib/calib2
  results in items 3-5).
- Not dependent on them: clean results (items 1, 6, 7), the attested-noise results (real
  spellings), and the clean-accuracy side of the methods (item 5).

---

## 1. Main findings (headline)

1. **Clean test: char TF-IDF and XLM-R tie for best single model** (the all-four ensemble is more
   accurate, 0.786; item 7). Macro-F1 char TF-IDF 0.770 [0.755, 0.784],
   XLM-R 0.770 ± 0.004 [0.756, 0.783]; paired difference 0.000 [-0.010, +0.011]. BiLSTM + FastText
   0.754 ± 0.005 [0.741, 0.768]; word TF-IDF 0.746 [0.732, 0.762].
   *Source:* 01 §6.6, `model_comparison_seeds.csv`, `model_pairwise_bootstrap.csv`.
2. **Re-spelling key hate words is the most damaging noise.** Changing only key-word occurrences
   (4.2% of words) lowers hate recall by 0.093-0.165, vs at most 0.004 for a matched control that
   changes the same number of other words; extra macro-F1 drop (targeted - control) is significant
   for every model, e.g. word TF-IDF +0.048 [0.037, 0.060], XLM-R +0.032 [0.024, 0.040]. It holds
   in both sensitivity checks (recall drop 0.089-0.149 with equal word counts, 0.084-0.145 without
   odd forms; all extra drops significant). *Source:* 04 §12.4, 12.6, `targeted_runs.csv`,
   `targeted_vs_control_bootstrap.csv`, `sensitivity_equal_counts.csv`, `sensitivity_no_odd_targeted.csv`.
   *Status:* confirmed (status updated 2026-12-07).
3. **Average spelling noise mostly costs hate recall.** With about half of the words re-spelled
   (46%), hate recall falls 0.053-0.126 and 8.7-14.7% of predictions flip, while macro-F1 falls
   only 0.023-0.053. *Source:* 02 §8.4, `bias_summary.csv`.
4. **Which model is "most robust" depends on how realistic the noise is.** Under single-change
   noise XLM-R drops more than the BiLSTM (random 50%: +0.010 [0.002, 0.018]); under realistic
   multi-change noise they tie (+0.002 [-0.006, +0.010]); under key-word noise char TF-IDF is
   best (vs XLM-R -0.010 [-0.018, -0.002]; without odd forms -0.008 [-0.015, -0.000]; weakened:
   not significantly better than the BiLSTM at 50% with equal word counts, F12.3). Char
   TF-IDF is never significantly worse than another model; word TF-IDF is the least robust in
   every setting (e.g. multi-change 50%: char -0.015 [-0.027, -0.003] vs word; without odd forms
   the word TF-IDF gap stays significant only against the BiLSTM, -0.009 [-0.018, -0.001]).
   *Source:* `bias_drop_bootstrap.csv`, `multi_model_bootstrap.csv`, `targeted_model_bootstrap.csv`,
   `sensitivity_no_odd_multi_pairs.csv`, `sensitivity_no_odd_targeted_pairs.csv`.
5. **Our generated noise is gentler than real spelling variation.** Single-change rules alter
   1.10 letters per word on average, vs 1.61 for real BanTH same-word spellings and 2.26 for
   Dakshina; drops measured with single-change noise are lower bounds.
   *Source:* 04 §10.1, `edit_distance_comparison.csv`.
6. **Standard defenses help only partly.** Augmentation: on random/attested noise gains are small
   and model-specific (word TF-IDF random 25% +0.008 [0.001, 0.015]; XLM-R attested 50% +0.007
   [0.002, 0.011]); on targeted noise, with val-matched thresholds, word TF-IDF (+0.018
   [0.009, 0.027]) and XLM-R (+0.009 [0.004, 0.015]) gain at 100%, the BiLSTM does not (+0.004
   [-0.001, +0.009]) and char TF-IDF does not. Lookup normalization: no fair-test gain has a CI
   above 0. Post-hoc (F18.14): judged with the later Phase 2b success rule and M4's fair types,
   augmentation passes for word TF-IDF and XLM-R (2 of 3 fair types, at threshold 0.5 and matched),
   not for char TF-IDF or the BiLSTM. *Source:* `aug_bootstrap_gain.csv`,
   `targeted_aug_bootstrap_matched.csv`, `norm_bootstrap_gain.csv`, `posthoc_aug_success.csv`.
7. **Ensembles add accuracy, not robustness (M0).** Averaging saved models' hate probabilities
   raises clean macro-F1 (char TF-IDF + XLM-R 0.782, +0.012 [0.006, 0.018] vs XLM-R; all four
   0.786), but each ensemble's drop falls between its members' drops; no ensemble is significantly
   more robust than its best member on two fair noise types, so M0 fails the success rule.
   The all-four ensemble is, together with the single M10 XLM-R (headline 11), our most accurate
   classifier (clean macro-F1 0.786), and M0 shows
   that accuracy and robustness are separate goals: combining models raised accuracy at every
   noise level without lowering the drop.
   *Source:* 05 §15, `m0_clean.csv`, `m0_vs_best_member.csv`, `m0_success.csv`. *Status:* confirmed (2026-12-01).
8. **A phonetic key helps models trained from scratch, not the pretrained transformer (M1).** The
   chosen key level (K2, merging consonant spellings) makes word TF-IDF and the BiLSTM more accurate
   (+0.012, +0.011) and more robust to key-word re-spelling (targeted 100%: -0.019, -0.015), with no
   gain on multi-change or calib2 noise. Levels that also merge vowels are more robust but cost
   accuracy (K3; K2.5 for char TF-IDF). Of the chosen level, only the keyed BiLSTM passes the
   success rule, narrowly and only with threshold matching (word TF-IDF at the non-chosen K2.5 also
   passes on test, C19). The key does not help XLM-R: no clean gain (-0.009 at threshold 0.5, not
   significant after threshold matching), one of three fine-tuning runs collapsed, the robustness
   gain is limited to key-word noise, and it fails the success rule. *Source:* 05 §16, `m1_clean.csv`,
   `m1_vs_original.csv`, `m1_success.csv`, `m1_k25_success.csv`, `m1_xlmr_clean.csv`,
   `m1_xlmr_vs_original.csv`, `m1_xlmr_success.csv`, `m1_xlmr_collapse_check.csv`.
   *Status:* confirmed (M1 final result, 2026-12-02; status updated 2026-12-07).
9. **Subword regularization costs XLM-R accuracy and fails on val (M5).** Fine-tuning XLM-R on
   sampled subword splits (alpha 0.1, chosen on val) lowers clean val macro-F1 from 0.774 to 0.737
   (-0.037, seed 42), more than the 0.005 limit, so M5 fails on val; its smaller val drops (mean
   0.018 vs 0.030) come with this lower starting point and more predicted hate. 2 of 3 M5 fine-tuning
   runs collapsed, vs 0 of 6 earlier XLM-R runs. A one-seed test observation (not a method result)
   shows the same pattern: clean -0.026, smaller drops mainly through a smaller hate recall drop,
   lower hate precision, and no clear reduction of the extra flips on unseen spellings (F17.6-F17.7).
   *Source:* 05 §17, `m5_alpha_choice_val.csv`, `m5_collapse_check.csv`, `m5_seed42_obs_clean.csv`,
   `m5_seed42_obs_extra_flips.csv`. *Status:* confirmed (M5 final result, approved 2026-12-06).
10. **Consistency training adds accuracy, not much robustness (M4).** Training on each comment and
   its re-spelled copy with a consistency term (same copies as augmentation) raises clean macro-F1
   (BiLSTM +0.006 [+0.001, +0.012]; XLM-R +0.005 [-0.001, +0.011], threshold matched +0.006
   [+0.000, +0.013]) with higher hate precision, and no run collapsed. Robustness gains are small:
   none for the BiLSTM; for XLM-R only on the attested part of key-word noise (100%: -0.004) and
   on weaker rules-based tests, not on random or attested noise. It is never more robust than
   augmentation with the same copies, and fails the success rule for both models. Unlike the
   earlier XLM-R methods, it did not cost XLM-R clean accuracy (open question, Section 5).
   *Source:* 05 §18, `m4_bilstm_clean.csv`, `m4_bilstm_success.csv`, `m4_xlmr_clean.csv`,
   `m4_xlmr_vs_reference.csv`, `m4_xlmr_success.csv`. *Status:* confirmed (M4 final result, approved 2026-12-07).
11. **Phonetic-consistency training gives the most accurate single model, but robustness only to
   key-word noise (M10).** Fine-tuning XLM-R with a consistency term between each comment, its
   phonetic-key (K2) version and its re-spelled copy, then testing on normal text, raises clean
   macro-F1 from 0.770 to 0.786 (+0.016 [+0.008, +0.023]; threshold matched +0.017; +0.011 over
   M4) with higher hate precision (0.696 vs 0.665), and no run collapsed. It is more robust than
   the original only on key-word noise (targeted 100%: -0.009; attested part -0.006; hate recall
   drop 0.089 vs 0.119), not on random, attested, multi-change or calibrated noise, and never
   significantly more robust than M4. It fails the success rule (1 of 3 fair types). Like M4 and
   the ensembles, it adds accuracy rather than robustness. An ablation with the same views and no
   consistency term (lambda 0) shows that most of the clean gain comes from the extra training views
   (ablation +0.012 over the original; M10 +0.004 over the ablation, not significant, +0.007 threshold
   matched), while the consistency term adds key-word robustness (targeted 100%: -0.007 vs the
   ablation). *Source:* 05 §19, `m10_xlmr_clean.csv`, `m10_xlmr_vs_reference.csv`,
   `m10_xlmr_success.csv`, `m10_xlmr_summary.csv`, `m10_ablation_clean.csv`, `m10_ablation_reading.csv`.
   *Status:* confirmed (M10 result and ablation, approved 2026-12-07).
12. **The key-word effect replicates on a second dataset (TB-OLID, offensive language).** With the
   noise generators unchanged, re-spelling the top 100 TB-OLID key words (5.5% of words) costs
   0.034-0.070 macro-F1 and 0.08-0.18 offensive recall, while the matched control costs about 0
   (significant for all 4 models, also with 68 and 300 key words); random noise on 46% of words
   costs 0.026-0.055, as on BanTH. Word TF-IDF is again the least robust to key words; char TF-IDF
   is the most accurate model on TB-OLID (0.722 vs XLM-R 0.690) and is less robust than XLM-R in
   only one setting (300 key words, 100%). BanTH-trained models transfer well once the threshold
   is set on TB-OLID val (0.704-0.719, same as in-domain) and lose less to TB-OLID's key words
   than in-domain models, so the fragility follows each model's own training key words.
   *Source:* 06 §21-23, `tbolid_targeted_vs_control.csv`, `tbolid_indomain_vs_xlmr.csv`,
   `tbolid_cross_clean_gaps.csv`, `tbolid_cross_vs_reference.csv`. *Status:* confirmed (approved 2026-12-07).
13. **No robustness method passes on TB-OLID, and longer XLM-R training does not help.** The
   pre-registered long XLM-R schedule (at most 10 epochs) never reached its cap, but it is not better
   on clean test (0.672 vs 0.690 for 4 epochs, -0.018 [-0.035, -0.002]) and not more robust, so the
   under-training explanation (C30) was wrong: XLM-R is weaker on TB-OLID for another reason. With the Phase 2b methods on
   TB-OLID, no method meets the success rule: augmentation helps char TF-IDF on 2 fair types but
   costs 0.011-0.012 clean macro-F1; the phonetic key (M1) helps word TF-IDF and the BiLSTM only on
   key-word noise; no ensemble passes; M10 collapsed on seed 42 and stopped; the BanTH methods show
   no gain on random noise on TB-OLID. As on BanTH, the methods add accuracy (augmented XLM-R +0.036)
   more often than robustness. *Source:* 06 §24-27, `tbolid_xlmr_long_audit.csv`,
   `tbolid_long_pairwise.csv`, `tbolid_stage5_success.csv`. *Status:* confirmed (approved 2026-12-07).
14. **Romanized pre-training helps XLM-R on TB-OLID but not on BanTH; English hate pre-training does
   not help.** tlit (XLM-R further pre-trained on Romanized Bangla) ties with XLM-R on BanTH, clean
   (0.770 vs 0.770) and under every noise type, but on TB-OLID it is clearly more accurate (0.732 vs
   0.690, +0.042 [0.021, 0.063]) and level with char TF-IDF (+0.010 [-0.017, +0.036]). HateBERT
   (English hate-domain BERT) ties on clean BanTH (0.766) but drops more than XLM-R under realistic
   multi-change and calib2 noise at 50% (+0.009). Neither transformer reacts differently from XLM-R
   to unseen spellings. On BanTH, char TF-IDF stays significantly more robust than both new models
   (random 50%, calib2, key words); on TB-OLID, tlit is more robust than char TF-IDF only in the two
   key-word sensitivity settings (68 and 300 key words at 100%), not with the main 100 key words.
   *Source:* 06 §28, `step11_clean_pairwise.csv`, `step11_banth_vs_reference.csv`,
   `step11_tbolid_vs_reference.csv`, `step11_seen_unseen.csv`. *Status:* confirmed (approved 2026-12-08;
   user's reading: Romanized pre-training helps only on small data and does not reduce spelling
   sensitivity; HateBERT does not help).

---

## 2. Findings by section

### Section 2: Data (notebook 01)
- **F2.1 Class balance is identical in all splits:** 28.43% hate (train 8,495 / 29,879; val
  1,062 / 3,736; test 1,062 / 3,735). *Source:* 01 §2.3, `class_balance.csv`. *Status:* confirmed (2026-11-27).
- **F2.2 Data are clean:** no missing, empty or exact-duplicate texts; near-duplicates train 57,
  val 3, test 3; texts shared across splits: train-val 14, train-test 9, val-test 2.
  *Source:* 01 §2.4, `data_quality.csv`, `split_overlap.csv`. *Status:* confirmed (2026-11-27).
- **F2.3 Comments are short:** median 7 words in every split (train mean 10.2, 95th percentile 27,
  99th 55). *Source:* 01 §2.5, `text_length_stats.csv`. *Status:* confirmed (2026-11-27).
- **F2.4 Spelling variation is common in BanTH itself:** e.g. the word for "good" appears as
  valo 1,051, vlo 178, balo 109, bhalo 106, vhalo 35 times; "now" as akhon 636, ekhon 424, akon 206.
  *Source:* 01 §2.8, `spelling_variants_handpicked.csv`, `spelling_variants_auto.csv`. *Status:* confirmed (2026-11-27).

### Section 3: Preprocessing (notebook 01)
- **F3.1 Cleaning never changes spelling:** only lowercasing, @mentions, URLs and whitespace;
  90.0% of train texts change (almost all by lowercasing), 4 mentions and 0 URLs removed in train,
  0 unexpected changes. *Source:* 01 §3.4-3.5, `cleaning_report.csv`. *Status:* confirmed (2026-11-27).
- **F3.2 Emojis are kept and some carry label signal:** hate rate with 😡 49.8%, 🤬 56.8%, ❤ 5.1%
  (base rate 28.4%). *Source:* 01 §3.2, `emoji_hate_rate_train.csv`. *Status:* confirmed (2026-11-27).

### Sections 4-6: Models and comparison (notebook 01)
- **F4.1 TF-IDF settings chosen on val:** word C = 3.0 (val macro-F1 0.750), char C = 1.0 (0.769).
  *Source:* 01 §4.3, `tfidf_tuning_val.csv`. *Status:* confirmed (2026-11-27).
- **F4.2 TF-IDF test macro-F1:** word 0.746, char 0.770 (majority class 0.417).
  *Source:* 01 §4.5, `baseline_scores.csv`. *Status:* confirmed (2026-11-27).
- **F5.1 BiLSTM setting chosen on val with 3 seeds:** lr 1e-3, dropout 0.3, mean+max pooling,
  val 0.7654 ± 0.0015 (next best 0.7621 ± 0.0037 and 0.7609 ± 0.0016).
  *Source:* 01 §5.9, `bilstm_tuning_val.csv`, `bilstm_seed_selection_val.csv`. *Status:* confirmed (2026-11-30).
- **F5.2 BiLSTM test:** macro-F1 0.7543 ± 0.0051, hate F1 0.650 ± 0.017, hate recall
  0.658 ± 0.063 (recall varies most between seeds). *Source:* 01 §5.10, `bilstm_seed_summary.csv`.
  *Status:* confirmed (2026-11-30).
- **F6.1 XLM-R (3 seeds, schedule B):** test macro-F1 0.7702 ± 0.0036, val 0.7712 ± 0.0074,
  hate recall 0.682 ± 0.008. *Source:* 01 §6.5, `xlmr_seed_summary.csv`, `xlmr_seed_scores.csv`.
  *Status:* confirmed (2026-11-30).
- **F6.2 Paired comparison (test macro-F1):** char vs XLM-R +0.000 [-0.010, +0.011] (tie);
  char vs BiLSTM +0.016 [0.004, 0.028]; XLM-R vs BiLSTM +0.016 [0.006, 0.027]; char vs word
  +0.024 [0.010, 0.037]; XLM-R vs word +0.024 [0.011, 0.038]; BiLSTM vs word +0.008
  [-0.005, +0.021] (not significant). *Source:* 01 §6.6, `model_pairwise_bootstrap.csv`.
  *Status:* confirmed (2026-11-30).

### Section 7: Spelling rules and noise (notebook 02)
- **F7.1 391 spelling rules from Dakshina** (each seen in at least 200 spelling pairs), in 9 types;
  vowel swap is the most frequent type (55 rules, 199,254 pairs).
  *Source:* 02 §7.2, `spelling_rules.csv`, `spelling_rule_types.csv`. *Status:* confirmed (2026-11-30).
- **F7.2 English words are protected:** without the filter 623 of 8,019 rule changes (7.8%) would
  hit English words; with the Brown + modern list, 0. *Source:* 02 §7.6, `english_skip_check.csv`.
  *Status:* confirmed (2026-11-30).
- **F7.3 Attested spellings:** 4,366 spelling pairs for 2,206 words, from BanTH train only
  (e.g. valo -> vlo, balo, bhalo). *Source:* 02 §7.5, `attested_variants.csv`. *Status:* confirmed (2026-11-30).
- **F7.4 Realism on train:** 42.9% of rule-generated spellings already occur in BanTH train,
  vs 23.9% for random letter edits (attested 100% by design).
  *Source:* 02 §7.7, `perturb_realism_train.csv`. *Status:* confirmed (2026-11-30).
- **F7.5 Noisy test sets:** 27 official sets (3 types x 10/25/50% x 3 seeds) + 9 matched sets.
  Words actually changed: attested 4.75 / 11.82 / 23.56%, rules 9.34 / 23.13 / 46.33%, random
  9.29 / 23.03 / 46.16%. *Source:* 02 §7.8-7.10, `noisy_test_overview.csv`. *Status:* confirmed (2026-11-30).

### Section 8: Bias measurement (notebook 02)
- **F8.1 Noise mostly costs hate recall:** at 25% (rules/random) recall drop 0.035-0.058, flips
  5.1-8.1%; at 50% recall drop 0.053-0.126, flips 8.7-14.7%, macro-F1 drop 0.023-0.053.
  *Source:* 02 §8.4, `bias_summary.csv`. *Status:* confirmed (2026-11-30).
- **F8.2 Word TF-IDF is the least robust:** 50% rules noise, gaps in drop vs word TF-IDF: char
  -0.024 [-0.037, -0.011], BiLSTM -0.025 [-0.036, -0.014], XLM-R -0.016 [-0.028, -0.004].
  *Source:* 02 §8.7, `bias_drop_bootstrap.csv`. *Status:* confirmed (2026-11-30; still holds under multi-change, F11.4).
- **F8.3 XLM-R drops more than the BiLSTM at 50% single-change noise:** rules +0.009 [0.001, 0.017],
  random +0.010 [0.002, 0.018]. *Source:* 02 §8.7, `bias_drop_bootstrap.csv`.
  *Status:* superseded (2026-12-01): holds only for single-change noise (Section 3).
- **F8.4 Real spellings hurt least on the same words:** matched sets at 25% (11.8% of words),
  macro-F1 drop attested 0.001-0.006 vs rules 0.004-0.013 and random 0.006-0.014.
  *Source:* 02 §8.6, `bias_matched_25.csv`. *Status:* confirmed (2026-11-30); caveat C1.
- **F8.5 Unseen spellings hurt XLM-R, not the BiLSTM:** 56.4% (rules) and 75.5% (random) of new
  spellings never occur in train (attested 0%). With one changed word, unseen spellings raise
  XLM-R flips in all 4 settings (+1.1 to +2.3 points, e.g. random 50%: 7.09 -> 9.40%), not the
  BiLSTM's (7.09 -> 6.54%); word TF-IDF flips more when the new spelling is a known word.
  *Source:* 02 §8.11, `bias_unseen_share.csv`, `bias_seen_unseen.csv`. *Status:* confirmed (2026-11-30).
- **F8.6 RQ3, rule types differ little:** flip rate averaged over models 4.4-5.7% for the 8 main
  types (vowel swap highest, consonant changes lowest); word TF-IDF is hit hardest by h add (12.3%).
  *Source:* 02 §8.8, `bias_rq3_rule_types.csv`. *Status:* confirmed (2026-11-30).
- **F8.7 Emojis do not cushion the spelling drop:** removing emojis changes drops by -0.0017 to
  +0.0021. *Source:* 02 §8.9, `bias_emoji_ablation.csv`. *Status:* confirmed (2026-11-30).
- **F8.8 Topic check inconclusive:** no consistent flip difference for "hasina" (117 comments) or
  "police" (202); "meye" comments flip 15.0-20.3% vs 6.3-9.7% but n = 20.
  *Source:* 02 §8.10, `bias_topic_check.csv`. *Status:* confirmed (2026-11-30).

### Section 9: Augmentation and normalization (notebook 03)
- **F9.1 Augmented train and clean scores:** 29,879 comments + 22,778 re-spelled copies (25% rules
  noise, seed 1000); clean test macro-F1 changes by -0.0025 to +0.0027 (XLM-R 0.770 -> 0.768).
  *Source:* 03 §9.1.6, `aug_comparison.csv`. *Status:* confirmed (2026-12-01).
- **F9.2 Big gains only under rules noise (not a fair test):** 50% drop word TF-IDF 0.048 -> 0.023,
  XLM-R 0.032 -> 0.019. *Source:* 03 §9.1.6, `aug_comparison.csv`. *Status:* confirmed (2026-12-01).
- **F9.3 Fair-noise gains are small and model-specific:** word TF-IDF random 25% +0.008
  [0.001, 0.015] (matched threshold 25%: +0.009 [0.002, 0.016]; 50%: +0.010 [0.001, 0.019]);
  XLM-R attested 50% +0.007 [0.002, 0.011] (matched 25%: +0.004 [0.001, 0.008]); BiLSTM and char
  TF-IDF: no CI above 0. *Source:* 03 §9.1.9, `aug_bootstrap_gain.csv`. *Status:* confirmed (2026-12-01).
- **F9.4 BiLSTM and XLM-R shift toward predicting hate after augmentation:** % predicted hate
  29.1 -> 31.7 and 29.2 -> 31.4; hate precision 0.646 -> 0.628 and 0.664 -> 0.643. With
  val-matched thresholds (0.447-0.628) none of the BiLSTM's gains is significant.
  *Source:* 03 §9.1.7-9.1.9, `aug_comparison.csv`, `aug_thresholds.csv`, `aug_bootstrap_gain.csv`.
  *Status:* confirmed (2026-12-01).
- **F9.5 Lookup normalization does not help:** 1,498 attested spellings mapped to 713 canonical
  ones; clean macro-F1 changes by at most 0.0013; on fair tests (random, rules) gains range
  -0.002 to +0.004 and no CI is above 0. *Source:* 03 §9.2, `norm_comparison.csv`,
  `norm_bootstrap_gain.csv`. *Status:* confirmed (2026-12-01).

### Section 10: Noise diagnosis (notebook 04)
- **F10.1 Real users change more letters per word:** mean edit distance BanTH same-word pairs 1.61
  (47.4% change 2+ letters), Dakshina 2.26 (68.2%); our rules 1.10 (10.3%), random 1.25 (25.3%,
  all swaps), attested noise 1.09. *Source:* 04 §10.1, `edit_distance_comparison.csv`. *Status:* confirmed (2026-12-01).
- **F10.2 Key words are rarely hit by our noise:** key words (top 300 hate log-odds in train, seen
  in 10+ comments) are 4.4% of changed words at 25% rules/random noise, about their share of
  changeable test words. *Source:* 04 §10.2, `keywords_train.csv` + `data/processed/noisy/changes.csv`.
  *Status:* confirmed (2026-12-01).
- **F10.3 When a key word changes, models fail:** all changed comments at 25%: flips 16.2-30.9% vs
  5.1-8.1% without a key word, hate recall drop 0.135-0.304 vs -0.002 to 0.023; with exactly one
  changed word: flips 14.9-34.2% vs 4.4-7.2%. *Source:* 04 §10.2, `keyword_flips.csv`.
  *Status:* confirmed (2026-12-01); caveat C9.

### Section 11: Multi-change noise (notebook 04)
- **F11.1 Multi-change noise matches real edit distances:** 1.58 letters per word vs 1.61 real
  (total variation distance 0.016; single rules 0.371), on exactly the same words as the rules sets.
  *Source:* 04 §11.3, `multi_edit_distance_match.csv`. *Status:* confirmed (2026-12-01).
- **F11.2 Realism of multi-change spellings:** 100% pass the same-word check (single rules 98.5%),
  but only 31.3% already occur in BanTH train (single rules 42.9%); 10.41% show an odd sign
  (single rules 6.26%, attested noise 0.22%). *Source:* 04 §11.3, 11.8, `multi_realism.csv`,
  `multi_odd_forms.csv`. *Status:* F11.2 realism confirmed (2026-12-01); odd-form count draft (pending the human realism test).
- **F11.3 Realistic noise hurts letter-level models more:** extra drop (multi - single, 50%):
  char +0.010 [0.004, 0.017], BiLSTM +0.012 [0.007, 0.017], XLM-R +0.005 [-0.000, +0.011],
  word +0.001 [-0.005, +0.008]. *Source:* 04 §11.5, `multi_vs_single_bootstrap.csv`. *Status:* confirmed (2026-12-01).
- **F11.4 Under realistic noise only word TF-IDF stays clearly less robust:** 50% gaps vs word:
  char -0.015 [-0.027, -0.003], BiLSTM -0.014 [-0.025, -0.002], XLM-R -0.012 [-0.024, +0.000];
  XLM-R vs BiLSTM +0.002 [-0.006, +0.010]; char vs XLM-R -0.003 [-0.013, +0.006].
  *Source:* 04 §11.7, `multi_model_bootstrap.csv`. *Status:* confirmed (status updated 2026-12-07). Sensitivity (F12.6): without
  odd forms the three robust models tie even more closely (gaps -0.000 to +0.000) and word TF-IDF
  is significantly less robust only than the BiLSTM.
- **F11.5 Augmentation on multi-change noise (weaker test):** only word TF-IDF gains (25%: +0.011
  [0.004, 0.018]; 50%: +0.011 [0.001, 0.019]). *Source:* 04 §11.5, `multi_aug_bootstrap.csv`.
  *Status:* confirmed (2026-12-01).

### Section 12: Targeted key-word noise (notebook 04)
- **F12.1 Setup and coverage:** 283 changeable key words (17 English ones skipped) occur in 969 test
  comments (26%); 50.0% of their occurrences have attested spellings (other words 50.7%), so the
  matched control uses the same mix of real and multi-change spellings.
  *Source:* 04 §12.1, `targeted_attested_coverage.csv`. *Status:* confirmed (status updated 2026-12-07).
- **F12.2 Key-word noise vs matched control:** at 100% (4.16% of words), hate recall drop word
  0.165, BiLSTM 0.122, XLM-R 0.119, char 0.093 vs at most 0.004 for the control; changed comments
  flip 13.9-28.8% vs 3.8-5.7%; all 8 targeted - control gaps significant (e.g. BiLSTM +0.037
  [0.028, 0.045]). *Source:* 04 §12.4, `targeted_runs.csv`, `targeted_changed_comments.csv`,
  `targeted_vs_control_bootstrap.csv`. *Status:* confirmed (status updated 2026-12-07).
- **F12.3 Char TF-IDF is most robust to key-word noise** (gap in macro-F1 drop, char minus the
  other model; negative = char more robust):

  | Char TF-IDF vs | Main 50% | Main 100% | Equal counts 50% | Equal counts 100% | No odd forms 100% |
  |---|---|---|---|---|---|
  | XLM-R | -0.006 [-0.011, -0.001] | -0.010 [-0.018, -0.002] | -0.005 [-0.010, -0.001] | -0.009 [-0.016, -0.001] | -0.008 [-0.015, -0.0002] |
  | BiLSTM | -0.005 [-0.009, -0.0001] | -0.012 [-0.021, -0.004] | **-0.004 [-0.009, +0.0003]** | -0.011 [-0.020, -0.004] | -0.009 [-0.017, -0.002] |
  | Word TF-IDF | -0.012 [-0.018, -0.006] | -0.027 [-0.038, -0.016] | -0.009 [-0.015, -0.004] | -0.021 [-0.031, -0.011] | -0.022 [-0.032, -0.012] |

  XLM-R vs BiLSTM: no significant gap in any check (e.g. main 100% -0.002 [-0.011, +0.006]).
  *Source:* 04 §12.4, 12.6, `targeted_model_bootstrap.csv`, `sensitivity_equal_counts_pairs.csv`,
  `sensitivity_no_odd_targeted_pairs.csv`. *Status:* **weakened** (2026-12-01): char TF-IDF is
  significantly more robust than word TF-IDF and XLM-R in every check, and than the BiLSTM at 100%
  in every check, but **not than the BiLSTM at 50% with equal word counts** (CI includes 0). The
  XLM-R margin without odd forms is thin (upper CI -0.0002); the no-odd-forms check was run at
  100% only. With equal word counts the BiLSTM is no longer significantly more robust than word
  TF-IDF (50%: -0.005 [-0.011, +0.0005]; 100%: -0.009 [-0.020, +0.001]).
- **F12.4 Augmentation on key-word noise (default threshold):** gains at 100%: word +0.015
  [0.007, 0.024], XLM-R +0.013 [0.008, 0.019], BiLSTM +0.010 [0.006, 0.015], char +0.002
  [-0.003, +0.007]; no gain on the control; mostly fewer hate -> non-hate flips; BiLSTM and XLM-R
  precision still about 0.02 lower. *Source:* 04 §12.5, `targeted_aug_bootstrap.csv`,
  `targeted_aug_comparison.csv`. *Status:* confirmed (status updated 2026-12-07); the BiLSTM part is superseded by F12.8.
- **F12.5 Sensitivity (a), equal word counts:** treating the 354 comment-runs where the control
  changed fewer words as unchanged, every targeted - control gap stays significant (100%: word
  +0.041 [0.031, 0.052], BiLSTM +0.035 [0.027, 0.043], XLM-R +0.029 [0.022, 0.037], char +0.020
  [0.013, 0.027]); hate recall drop at 100% 0.089-0.149. *Source:* 04 §12.6,
  `sensitivity_equal_counts.csv`. *Status:* confirmed (status updated 2026-12-07).
- **F12.6 Sensitivity (b), without odd forms** (comments with an odd spelling count as unchanged:
  5,416 of 19,111 multi-change and 477 targeted/control comment-runs):
  - Multi-change still hurts char TF-IDF and the BiLSTM more than single rules (50%: +0.008
    [0.003, 0.014] and +0.008 [0.004, 0.012]); XLM-R +0.001 [-0.004, +0.006], word -0.002.
  - Multi-change 50% model gaps: char vs XLM-R -0.000 [-0.007, +0.007], XLM-R vs BiLSTM +0.000
    [-0.007, +0.007]; vs word: BiLSTM -0.009 [-0.018, -0.001], char -0.009 [-0.018, +0.001],
    XLM-R -0.009 [-0.017, +0.000].
  - Targeted: all targeted - control gaps significant (100%: word +0.042 [0.032, 0.052], char
    +0.020 [0.013, 0.027]); recall drop 0.084-0.145; char TF-IDF still most robust (vs XLM-R
    -0.008 [-0.015, -0.000], vs BiLSTM -0.009 [-0.017, -0.002], vs word -0.022 [-0.032, -0.012]).
  *Source:* 04 §12.6, `sensitivity_no_odd_multi.csv`, `sensitivity_no_odd_multi_pairs.csv`,
  `sensitivity_no_odd_targeted.csv`, `sensitivity_no_odd_targeted_pairs.csv`. *Status:* confirmed (status updated 2026-12-07).
- **F12.7 Sensitivity (c), augmentation gain by spelling source:** keeping only comments whose
  key-word re-spellings are all attested (2,036 comment-runs) or all multi-change (1,969):
  - attested only, 100%: word +0.008 [0.003, 0.014], XLM-R +0.007 [0.003, 0.010], BiLSTM +0.005
    [0.002, 0.009], char +0.002 [-0.001, +0.006];
  - multi-change only, 100%: XLM-R +0.005 [0.002, 0.008]; word +0.003 [-0.002, +0.008], BiLSTM
    +0.002 [-0.001, +0.005], char -0.001 [-0.004, +0.002].
  Gains come mainly from real (attested) spellings, which the augmentation never used, so they
  are not just memorized generator patterns. *Source:* 04 §12.6, `sensitivity_aug_gain_by_source.csv`.
  *Status:* confirmed (status updated 2026-12-07).
- **F12.8 Sensitivity (d), threshold matching on targeted noise** (val thresholds from Section 9;
  original at 0.5): gains at 100%: word +0.018 [0.009, 0.027], XLM-R +0.009 [0.004, 0.015],
  BiLSTM +0.004 [-0.001, +0.009], char +0.002 [-0.003, +0.007]; no control gain. Clean precision
  at matched thresholds: BiLSTM 0.646 -> 0.642, XLM-R 0.664 -> 0.656. *Source:* 04 §12.6,
  `targeted_aug_bootstrap_matched.csv`, `targeted_aug_comparison_matched.csv`. *Status:* confirmed (status updated 2026-12-07).

### Section 13: Romanization habits, Dakshina vs BanTH (notebook 04)
Differences below may reflect region (Indian vs Bangladeshi), writing style (careful vs
social media) or both; they cannot be separated with these data (see C11).
- **F13.1 Many habits differ:** with the same pair filter for both sources (210,763 Dakshina and
  2,952 BanTH same-word pairs), 1,603 spelling alternations (direction ignored) were tested with
  Fisher exact tests; 134 differ at FDR 5% (Benjamini-Hochberg): 89 more common in BanTH, 45 in
  Dakshina. *Source:* 04 §13.1-13.2, `romanization_habits.csv`. *Status:* confirmed (2026-12-01; status updated 2026-12-07).
- **F13.2 Dakshina marks vowel length and alternates a/o far more:** pairs with a vowel-length
  change 20.7% vs 2.2% (q < 0.001); ee <-> i (middle) 67.3 vs 1.4 per 1,000 pairs; oo <-> u 35.8
  vs 0.7; a <-> o (middle) 259.2 vs 32.2. *Source:* 04 §13.2, `romanization_types.csv`,
  `romanization_habits.csv`. *Status:* confirmed (2026-12-01; status updated 2026-12-07).
- **F13.3 BanTH writers use habits that Dakshina lacks or rarely shows:** ch <-> s (middle, as in
  kichu / kisu) 16.6 vs 0.1 per 1,000 pairs; o <-> u (middle) 36.2 vs 3.0; c <-> ch (middle) 30.8
  vs 5.2; k <-> kh at the start (khub / kub) 4.1 vs 0 (Dakshina always writes kh at the start; the
  Dakshina rules contain no k <-> kh rule there, so our rules noise never produces it); all q < 0.001.
  *Source:* 04 §13.2, `romanization_habits.csv`. *Status:* confirmed (2026-12-01; status updated 2026-12-07).
- **F13.4 Not a vocabulary effect:** on the 457 Bangla words found in both sources, 71 of 89
  alternations still differ (FDR 5%) and 51 of the 53 alternations significant in both analyses
  keep the same direction. *Source:* 04 §13.3, `romanization_habits_shared_words.csv`.
  *Status:* confirmed (2026-12-01; status updated 2026-12-07).
- **F13.5 Link to our noise:** the Dakshina rules over-use vowel length and a/o alternation and
  miss common BanTH habits, which fits why only 42.9% of rule spellings occur in BanTH train (F7.4)
  and why some multi-change forms look odd (F11.2). *Source:* F13.2-F13.3, F7.4, F11.2.
  *Status:* confirmed (2026-12-01; status updated 2026-12-07).

### Section 14: Test suite for robustness methods (notebook 05)
- **F14.1 Calibrated noise (TESTING ONLY):** multi-change noise with the Dakshina rules re-weighted
  by BanTH train habits (135 of 391 rules, significant alternations from Section 13 only, weight
  capped at 10x either way) plus 131 directed BanTH-only rules (66 alternations, e.g. k <-> kh,
  ch <-> s, o <-> oi); odd forms are rejected during generation. *Source:* 05 §14.1,
  `calib_rules.csv`. *Status:* confirmed (2026-12-01; status updated 2026-12-07).
- **F14.2 Calibrated sets meet the targets:** at 25% (3 seeds), 0.00% odd forms (multi-change
  10.41%, rules 6.26%); 1.58 letters per word (distance to real 0.014; multi-change 0.016, rules
  0.371); 99.92% pass the same-word check; 0.05% of chosen words left unchanged; 36.82% of new
  test spellings occur in train (rules 43.55%, multi-change 31.40%). On train (Section 7.7 method):
  36.4% vs rules 42.9% and multi-change 31.3%. *Source:* 05 §14.2, `calib_checks.csv`,
  `calib_realism_train.csv`. *Status:* draft (2026-12-01; realism pending the human realism test); caveat C15.
- **F14.3 One shared evaluation for every model:** `src/method_eval.py` scores any model on 43 sets
  (clean; random, attested, multi-change, calibrated, calib2 at 25/50%; targeted and control at 50/100%)
  and reports macro-F1 drop with 95% CI, hate recall drop, hate precision, flip rate and
  direction, paired bootstrap vs a reference model and optional threshold matching. Reference
  results for the original models reproduce earlier sections (e.g. 50% random drop: word 0.053,
  char 0.026; 100% targeted char vs XLM-R -0.010 [-0.018, -0.002]). *Source:* 05 §14.3,
  `method_eval_reference_summary.csv`, `method_eval_reference_drops.csv`. *Status:* confirmed (2026-12-01; status updated 2026-12-07).
- **F14.4 Calibrated noise ranks models like multi-change noise:** 50% drop word 0.048
  [0.038, 0.059], XLM-R 0.038 [0.031, 0.045], BiLSTM 0.030 [0.022, 0.036], char 0.030
  [0.020, 0.038]; vs XLM-R: BiLSTM -0.008 [-0.016, -0.000], char -0.008 [-0.017, +0.001], word
  +0.011 [-0.001, +0.022]. *Source:* 05 §14.3, `method_eval_reference_drops.csv`,
  `method_eval_reference_vs_xlmr.csv`. *Status:* confirmed (2026-12-01; status updated 2026-12-07).

- **F14.5 calib2 (AUTOMATIC FILTER, NOT YET HUMAN-REVIEWED; testing only):** the calibrated
  generator with two automatic filters: (1) a BanTH-only rule is kept only if at least 3 of its
  supporting train pairs, and at least half, are clean (both spellings share a main Bangla reading
  with >= 80% of each word's alignments, and the new spelling is not English): 79 of 131 rules kept
  (e.g. t -> to, h -> ha, k -> ke and d -> do at the start dropped; k -> ko, h -> ho, j -> jo, v -> va
  kept); (2) any insertion inside a digraph (kh, gh, ch, jh, th, dh, ph, bh, sh) is refused. At 25%:
  0.00% odd forms, 0.00% digraph-splitting forms (calibrated 1.62%, multi-change 1.29%, rules 0.70%),
  1.57 letters per word (distance to real 0.02), 99.94% pass the same-word check, 0.08% of chosen
  words left unchanged; 37.84% of new test spellings and 36.9% of train re-spellings occur in train.
  *Source:* 05 §14.3, `calib2_rule_filter.csv`, `calib2_rules.csv`, `calib2_checks.csv`,
  `calib2_realism_train.csv`. *Status:* draft, automatic filter, not yet human-reviewed (2026-12-01);
  calib3 will be built from the manual review in `results/human/calib_rule_review.csv`.
- **F14.6 Reference results on calib2 (automatic filter, not yet human-reviewed):** 50% drop word
  0.051 [0.041, 0.062], XLM-R 0.035 [0.028, 0.043], BiLSTM 0.030 [0.023, 0.037], char 0.029
  [0.019, 0.037]; vs XLM-R: char 25% -0.007 [-0.013, -0.001] (50%: -0.006 [-0.016, +0.003]),
  BiLSTM not significant, word 50% +0.016 [0.005, 0.028]. *Source:* 05 §14.4,
  `method_eval_reference_drops.csv`, `method_eval_reference_vs_xlmr.csv`. *Status:* confirmed (2026-12-01; status updated 2026-12-07).

### Section 15: M0 ensemble baseline (notebook 05)
- **F15.1 Setup (no training):** weighted average of the saved models' P(hate), seed paired with
  seed (3 ensemble runs per pair with a seeded model); w (weight of the first part) chosen on val
  from {0.3, 0.4, 0.5, 0.6, 0.7} by mean val macro-F1 at threshold 0.5: char + XLM-R 0.6 (val
  0.7797), char + BiLSTM 0.6 (0.7798), BiLSTM + XLM-R 0.5 (0.7769), all four 0.6 on char + XLM-R
  and 0.4 on word + BiLSTM (0.7825; 0.5 gives 0.7824). Equal weights (0.5) and val threshold matching to each member are
  reported as checks. Saved probabilities reused; only the 18 multi-change, calib and calib2 sets
  were predicted. *Source:* 05 §15.1-15.2, `m0_weights_val.csv`, `m0_thresholds.csv`.
  *Status:* confirmed (2026-12-01).
- **F15.2 Ensembles are more accurate on clean test:** macro-F1 all four 0.786 ± 0.003, char +
  XLM-R 0.782 ± 0.004, BiLSTM + XLM-R 0.781 ± 0.002, char + BiLSTM 0.775 ± 0.002; vs the best clean
  member: char + XLM-R +0.012 [0.006, 0.018], BiLSTM + XLM-R +0.010 [0.005, 0.016], all four +0.015
  [0.009, 0.022] (vs XLM-R), char + BiLSTM +0.004 [-0.003, +0.012] (vs char). The clean rule
  (at most 0.005 lower) holds for every version. The all-four ensemble is our most accurate
  classifier. *Source:* 05 §15.4, `m0_clean.csv`. *Status:* confirmed (2026-12-01).
- **F15.3 Drops fall between the members' drops:** e.g. random 50% char + XLM-R 0.037 [0.029,
  0.044] vs char 0.026 and XLM-R 0.042; targeted 100% 0.026 [0.018, 0.034] vs char 0.024 and XLM-R
  0.034; calib2 50% 0.029 [0.022, 0.036] vs char 0.029. Ensembles stay about 0.01 macro-F1 above
  their best member at every noise level (point estimates), have higher hate precision and
  slightly fewer flips (random 50%: 9.2-9.6% vs 9.9-11.0% for char, BiLSTM, XLM-R), but hate recall
  drops are similar (targeted 100%: 0.102-0.118 vs char 0.093). *Source:* 05 §15.4,
  `m0_summary.csv`, `m0_drops.csv`. *Status:* confirmed (2026-12-01).
- **F15.4 Not more robust than the best member:** at the val weight and with equal weights, no
  ensemble is significantly more robust than its best member (smallest drop at that setting) on
  any fair noise type; char + XLM-R is significantly less robust than char at random 50% (+0.011
  [0.003, 0.019]). With threshold matching, only targeted 100% passes: BiLSTM + XLM-R -0.007
  [-0.012, -0.003] vs XLM-R, all four -0.007 [-0.013, -0.000] vs char (both single settings; on
  control both are slightly less robust than the BiLSTM). *Source:* 05 §15.4,
  `m0_vs_best_member.csv`, `m0_vs_members.csv`. *Status:* confirmed (2026-12-01).
- **F15.5 Success rule: M0 does not work.** At most 1 of 5 fair noise types (random, attested,
  multi-change, calib2, targeted) for any ensemble or version (needs 2). M0 shows that accuracy
  and robustness are separate goals. All results are in
  `method_comparison.csv` (270 rows, method M0_ensemble). *Source:* `m0_success.csv`.
  *Status:* confirmed (2026-12-01).

### Section 16: M1 Banglish phonetic key (notebook 05; done)
- **F16.1 Key designed before testing:** `src/phonetic_key.py`, written from general Bangla
  phonetics (not from the Dakshina rules, Section 13 habits or noisy sets) before any test. K1:
  lowercase, collapse repeated letters. K2: K1 + merge consonants that differ only in aspiration or
  write one Bangla sound (kh -> k, gh -> g, ch/c -> c, jh/z -> j, th -> t, dh -> d, ph/f -> f,
  bh/v -> b, sh/s -> s, q -> k; digraphs first). K3: K2 + first-letter vowel class (a/o -> a, i/y -> i)
  and all later vowels dropped. Examples: valo, bhalo -> balo (K2); vlo joins them only at K3;
  kal / khal (tomorrow / canal) merge at K2; valo / bal (good / swear word) merge at K3.
  *Source:* 05 §16.1. *Status:* confirmed (2026-12-02).
- **F16.2 Collision check (train words with a reliable main Bangla reading, share >= 0.8; 23,468
  words):** share of words that get the same key as a word with a different reading: K1 5.11%, K2
  15.86%, K3 81.88%; share merged with a same-reading word (useful merges): K1 5.09%, K2 11.20%,
  K3 31.31%. Distinct train tokens: 41,848 original, 38,755 K1, 33,552 K2, 10,143 K3. K1 collisions
  come mostly from double letters (bole / bolle, soman / somman), K2 from aspiration and s/sh
  (katha / kata, chup / cup, bal / val), K3 from vowels (na / nai, ki / ke, tor / tar, valo / bole).
  *Source:* 05 §16.2, `m1_collisions.csv`, `m1_collision_examples.csv`. *Status:* confirmed (2026-12-02).
- **F16.3 TF-IDF ablation and level choice (val only):** C = 3 for all six keyed TF-IDF models.
  Mean val macro-F1 (word, char): K1 0.7647, K2 0.7682, K3 0.7460 (original 0.7592); mean val drop
  over random, attested and multi-change val sets (50%, seed 42): K1 0.0364, K2 0.0343, K3 0.0139
  (original 0.0317). Rule fixed in advance: levels within 0.005 of the best clean val score (K1, K2),
  then the smallest val drop: K2. *Source:* 05 §16.3, `m1_tfidf_tuning_val.csv`,
  `m1_level_choice_val.csv`. *Status:* confirmed (2026-12-02).
- **F16.4 Clean test:** keyed word TF-IDF K2 0.758 vs 0.746 (+0.012 [0.004, 0.021]); keyed BiLSTM K2
  0.765 ± 0.001 vs 0.754 (+0.011 [0.003, 0.018]); keyed char TF-IDF K2 0.768 vs 0.770 (-0.002
  [-0.012, +0.007]); K3 lowers accuracy (char -0.030 [-0.043, -0.016], word -0.010 [-0.024, +0.004]).
  *Source:* 05 §16.5, `m1_clean.csv`. *Status:* confirmed (2026-12-02).
- **F16.5 Robustness: the key helps on key-word noise only.** Targeted 100% gap (keyed - original):
  word K1 -0.017 [-0.024, -0.009], word K2 -0.019 [-0.028, -0.010], BiLSTM K2 -0.015 [-0.022,
  -0.008] (hate recall drop 0.083 vs 0.122), char K2 -0.003 [-0.009, +0.004]; no gain on the
  matched control. No K2 model is significantly more robust on multi-change or calib2; char K2 is
  less robust on random 50% (+0.010 [0.001, 0.019]). K3 gains strongly on calib2, multi-change and
  targeted (word K3 multi 50% -0.041 [-0.052, -0.030]) but not on random (char K3 random 50% +0.019
  [0.007, 0.031]). *Source:* 05 §16.5, `m1_vs_original.csv`, `m1_summary.csv`. *Status:* confirmed (2026-12-02).
- **F16.6 Success rule (fair: attested, calib2, targeted, multi-change; random separate):** word
  TF-IDF K2 1 type (targeted) and char TF-IDF K2 0: fail. BiLSTM K2 at threshold 0.5: 1 type
  (targeted); its val hate rate differs (30.2% vs 28.2%), and with threshold matching it reaches 2
  types (attested 25% -0.004 [-0.007, -0.001], targeted 100% -0.014 [-0.021, -0.007]) with clean
  +0.009 [0.003, 0.016]: a narrow pass. K3 models reach 3 types but fail the clean rule. *Source:*
  `m1_success.csv`, `m1_thresholds.csv`. *Status:* confirmed (2026-12-02).
- **F16.7 Small fix K2.5 (one allowed fix, stopping rule):** K2 + vowel classes with every vowel
  kept: ee -> i and oo -> u when written exactly twice, o -> a, y -> i; e / ae NOT merged (ae mostly
  writes two sounds: jae / je). Written in `src/phonetic_key.py` before any K2.5 test (K1, K2, K3
  keys unchanged on all 41,016 train words). Collisions: 31.42% of words (useful merges 15.01%;
  e.g. tor / tar, kotha / koto, valo / bola, ai / oi); 28,381 distinct train tokens. Val (same
  rule as F16.3, four levels): K2.5 clean 0.7590, drop 0.0249; it is more than 0.005 below K2
  (0.7682), so **K2 stays the chosen level** and no K2.5 BiLSTM was trained. *Source:* 05 §16.6,
  `m1_k25_collisions.csv`, `m1_k25_collision_examples.csv`, `m1_k25_tfidf_tuning_val.csv`,
  `m1_k25_level_choice_val.csv`. *Status:* confirmed (2026-12-02).
- **F16.8 K2.5 TF-IDF on the 43 test sets:** word K2.5 clean 0.754 (+0.008 [-0.003, +0.019]) and
  more robust on targeted (100%: -0.032 [-0.041, -0.022]), multi-change (50%: -0.018 [-0.029,
  -0.006]) and calib2 (50%: -0.013 [-0.025, -0.002]), not on random or attested: it passes the
  success rule (3 types, also threshold matched). Char K2.5 clean 0.764 (-0.0065 [-0.0166, +0.0035])
  fails the clean rule; it is less robust on random 50% (+0.016 [0.006, 0.026]). K2.5 was not the
  val-chosen level, so this is a test-set observation (C19). *Source:* 05 §16.7, `m1_k25_clean.csv`,
  `m1_k25_vs_original.csv`, `m1_k25_success.csv`. *Status:* confirmed (2026-12-02).
- **F16.9 XLM-R on K2 text, seed 42 only:** best val macro-F1 0.763 (epoch 2) vs 0.774 for the
  original seed 42. Clean test 0.749 vs 0.773 (-0.0245 [-0.037, -0.012]; threshold matched -0.017
  [-0.029, -0.005]): fails the clean rule. It predicts more hate (val 31.9% vs 29.7%). At threshold
  0.5 it is more robust on targeted noise (50%: -0.007 [-0.013, -0.002]; 100%: -0.010 [-0.019, -0.002]; hate recall drop 0.080
  vs 0.111) and on calib 50%, not on attested, multi-change, calib2 or random; after threshold
  matching no gap is significant. Keyed text does not split into more XLM-R pieces (1.625 vs 1.708
  per val word). Preliminary success rule: fails. *Source:* 05 §16.8, `m1_xlmr_history_K2_seed42.csv`,
  `m1_xlmr_seed42_clean.csv`, `m1_xlmr_seed42_vs_original.csv`, `m1_xlmr_seed42_success.csv`.
  *Status:* confirmed as a seed-42 result (2026-12-02); the clean loss is superseded by the
  two-seed result (F16.12, Section 3).
- **F16.10 What M1 showed before the XLM-R seeds 43 and 44:** superseded by F16.13 (Section 3).
- **F16.11 Keyed XLM-R seeds 43 and 44; one collapsed run:** seeds 43 and 44 trained like seed 42
  (separate process, GPU checked before each). Seed 43 collapsed: lowest train loss 0.6948 (about
  ln 2), best val macro-F1 0.4172, 0% predicted hate on val (P(hate) 0.487 for every comment).
  Seed 44 trained normally (best val 0.7681, epoch 2). Collapse rule (added to CLAUDE.md on
  2026-12-02): lowest train loss >= 0.68 or one predicted class on val; collapsed runs are
  reported, excluded from means and listed in a separate all-seeds file; no replacement seed.
  Observation: 1 of 3 keyed XLM-R runs collapsed vs 0 of 6 earlier XLM-R runs (original and
  augmented; lowest train loss 0.336-0.458); we cannot tell whether keying caused it. With the
  collapsed run included, clean is -0.124 [-0.133, -0.116] and the robustness gaps are not
  meaningful (a constant prediction never flips). *Source:* 05 §16.9, `m1_xlmr_collapse_check.csv`,
  `m1_xlmr_all_seeds.csv`, `m1_xlmr_history_K2_seed43.csv`, `m1_xlmr_history_K2_seed44.csv`.
  *Status:* confirmed (2026-12-02; status updated 2026-12-07).
- **F16.12 Keyed XLM-R vs original XLM-R, seeds 42 and 44 (each vs the original of the same
  seed):** clean macro-F1 0.761 ± 0.017 vs 0.770 ± 0.005 (-0.0092 [-0.0177, -0.0006]; per seed
  -0.024 and +0.006); threshold matched 0.765 (-0.0045 [-0.0129, +0.0044], not significant). It
  predicts more hate (val 31.9% and 28.9% vs 29.7% and 28.5%; matched thresholds 0.564, 0.509) with
  lower hate precision (clean 0.636 vs 0.662). At threshold 0.5 it is more robust on targeted noise
  (50%: -0.006 [-0.010, -0.002]; 100%: -0.012 [-0.019, -0.006]; hate recall drop 0.084 vs 0.117),
  calib2 50% (-0.009 [-0.017, -0.002]), calib (25%, 50%) and attested 25% (-0.003 [-0.007, -0.000]),
  not on multi-change or random. With threshold matching only targeted stays significant (50%:
  -0.005 [-0.009, -0.001]; 100%: -0.009 [-0.015, -0.002]). Success rule: fails (threshold 0.5: 3
  fair types but clean -0.0092; threshold matched: clean -0.0045 but 1 type). *Source:* 05 §16.9,
  `m1_xlmr_clean.csv`, `m1_xlmr_thresholds.csv`, `m1_xlmr_summary.csv`, `m1_xlmr_vs_original.csv`,
  `m1_xlmr_success.csv`. *Status:* confirmed (2026-12-02; status updated 2026-12-07).
- **F16.13 Final M1 result:** the phonetic key helps models trained from scratch (word TF-IDF,
  BiLSTM: more accurate, +0.012 and +0.011, and more robust to key-word re-spelling) but not the
  pretrained transformer. The key does not help XLM-R: no clean gain (-0.009 at threshold 0.5, not
  significant after threshold matching), one of three fine-tuning runs collapsed, the robustness
  gain is limited to key-word noise, and it fails the success rule. At the chosen level the only
  pass is the keyed BiLSTM (narrow, threshold matched; F16.6); no keyed model is significantly more
  robust on random noise. 300 rows in `method_comparison.csv` (method M1_phonetic_key: K1, K2, K2.5,
  K3 TF-IDF, the K2 BiLSTM and the K2 XLM-R on seeds 42 and 44; new column
  `collapsed_runs_excluded` = seed43 for the keyed XLM-R rows, none elsewhere). *Source:*
  `m1_success.csv`, `m1_k25_success.csv`, `m1_xlmr_success.csv`, `method_comparison.csv`.
  *Status:* confirmed (2026-12-02; status updated 2026-12-07).

### Section 17: M5 subword regularization for XLM-R (notebook 05; done: failed on val)

- **F17.1 Method and sampler:** XLM-R is fine-tuned with sampled SentencePiece splits of the TRAIN
  texts (unigram model, all segmentations, Kudo 2018; cf. BPE-dropout, Provilkov et al. 2020); val
  and test use the normal tokenizer; schedule B and early stopping on clean val as in Section 6. In
  transformers 5.24 the XLM-R tokenizer ignores `sp_model_kwargs`, and sentencepiece's own sampling
  is not reproducible across processes (version 1, `sr_*`). Version 2 (`sr2_*`, `UnigramSampler` in
  `src/xlmr.py`) samples the same lattice per word with a seeded random generator. Checks: sampling
  off gives the tokenizer's ids for 29,879 of 29,879 train and 3,736 of 3,736 val texts; split
  distribution vs sentencepiece on the 50 most common train words: mean total variation 0.0435 vs
  0.0433 between two sentencepiece runs (alpha 0.1), 0.0329 vs 0.0334 (alpha 0.3); same splits after
  reseeding, also in two separate processes. *Source:* 05 §17.1, `m5_sampler_check.csv`.
  *Status:* confirmed (2026-12-06).
- **F17.2 How much sampling changes the input:** alpha 0.1 splits 83.7% of val words differently
  from the normal split (3.14 pieces per word vs 1.71; 33.9 vs 20.7 tokens per train text; 2.4% vs
  0.6% of texts cut at 128); alpha 0.3 61.4% (2.41 pieces per word). Examples at alpha 0.1: police
  -> p o l ic e, bangladesh -> ban gl ad es h (normal: police, bangla desh). *Source:* 05 §17.1,
  `m5_split_stats.csv`, `m5_split_examples.csv`. *Status:* confirmed (2026-12-06).
- **F17.3 Training runs (seed 42) and the collapse rule:** sr2 alpha 0.1 trained normally (train loss
  0.674, 0.585, 0.543, 0.512; best val macro-F1 0.7361 at epoch 3; 48.7 min). sr2 alpha 0.3
  collapsed (train loss 0.697, 0.683, 0.691, never below 0.68; epoch 3 predicted hate for every val
  comment, val 0.221; the saved epoch-2 model has val 0.668 and predicts 24.9% hate; 33.2 min).
  Version 1 alpha 0.1 collapsed (train loss 0.697, one class on val; label "sentencepiece sampler,
  not reproducible, collapsed"). Observation: 2 of 3 M5 runs collapsed, vs 0 of 6 earlier XLM-R runs
  (3 original, 3 augmented; F16.11). The first sr2 alpha 0.1 run crashed in epoch 3 (out of
  memory) and was re-run under the crash-recovery rule; epochs 1-2 of the re-run reproduce it
  exactly (train loss 0.6738, 0.5853; val 0.666, 0.7294). *Source:* 05 §17.2, `m5_training_curves.csv`,
  `m5_collapse_check.csv`, `m5_sr2_history_a0.1_seed42.csv`, `m5_sr2_history_a0.3_seed42.csv`,
  `m5_history_a0.1_seed42.csv`. *Status:* confirmed (2026-12-06).
- **F17.4 Alpha chosen on val: 0.1** (the only non-collapsed version 2 run; pre-registered
  contingency: if one alpha collapses, choose among the working ones). On val (seed 42) it is less
  accurate than the original XLM-R (clean macro-F1 0.7366 vs 0.7740, -0.037) and drops less under
  noise at 50% (mean 0.018 vs 0.030; random 0.025 vs 0.038, multi-change 0.025 vs 0.051, attested
  0.003 vs 0.002), but it also predicts more hate (32.3% vs 29.7% of val), so the smaller drops are
  partly a lower clean starting point. Not tested on test (F17.5). *Source:* 05 §17.2,
  `m5_alpha_choice_val.csv`. *Status:* confirmed (2026-12-06).
- **F17.5 Final M5 result: fails on val.** At alpha 0.1 the clean val loss (-0.037) is far beyond
  the success rule's 0.005 limit, and 2 of 3 M5 runs collapsed (F17.3). The run was not
  undertrained: val macro-F1 had peaked at epoch 3 (0.7361; 0.7348 at epoch 4) while only the train
  loss was still falling, so the one allowed small fix (up to 7 epochs) would not change the model
  and was not run. Decision (user, 2026-12-06): record M5 as failed; no further training, no seeds
  43 and 44. *Source:* `m5_alpha_choice_val.csv`, `m5_sr2_history_a0.1_seed42.csv`.
  *Status:* confirmed (2026-12-06).
- **F17.6 One-seed test observation (seed 42 only; not a method result):** sr2 alpha 0.1 vs the
  original XLM-R seed 42 on the 43 test sets. Clean macro-F1 0.747 vs 0.773 (-0.026 [-0.039,
  -0.013]; threshold matched, threshold 0.546: -0.019 [-0.032, -0.006]). At threshold 0.5 its drop
  is smaller on random (25%: -0.010 [-0.018, -0.002]; 50%: -0.018 [-0.029, -0.007]), targeted (50%:
  -0.012 [-0.017, -0.006]; 100%: -0.021 [-0.031, -0.013]), multi-change 50% (-0.012 [-0.023,
  -0.001]), calib 50% and attested 25% (-0.006 [-0.011, -0.000]); with threshold matching targeted
  (100%: -0.019 [-0.029, -0.009]), random 50% (-0.013 [-0.024, -0.003]) and calib 50% stay
  significant, multi-change 50% does not (-0.011 [-0.022, +0.000]). The gain is mostly in hate
  recall (recall drop targeted 100%: 0.035 vs 0.111; random 50%: 0.044 vs 0.097), with lower hate
  precision (random 50%: 0.586 vs 0.634) and similar flip rates (random 50%: 10.9% vs 10.7%) that
  go to hate more often (5.1% vs 3.9% of comments). The success rule, applied to this one seed,
  fails on the clean check (3 fair types at 0.5, 1 threshold matched). 30 rows in
  `method_comparison.csv` (method M5_subword_reg; new column `note`: "one seed (42), observation
  only; M5 failed on val; not a method result"). *Source:* 05 §17.3, `m5_seed42_obs_thresholds.csv`,
  `m5_seed42_obs_clean.csv`, `m5_seed42_obs_summary.csv`, `m5_seed42_obs_vs_original.csv`,
  `m5_seed42_obs_success.csv`. *Status:* confirmed (2026-12-06).
- **F17.7 Mechanism test, seen vs unseen spellings (Section 8 analysis, seed 42 only):** on the
  rules and random sets (56.4% and 75.5% of new spellings unseen in train), subword sampling does not
  clearly reduce the extra flips on unseen spellings. Extra flips (has unseen minus all seen,
  percentage points), sr2 minus original: -1.35 to +0.98 across the 8 settings (6 of 8 negative,
  all 4 rules settings negative), every paired bootstrap 95% CI includes 0; with one changed word,
  random 50%: original 6.53% -> 9.08% (+2.55), sr2 6.53% -> 8.73% (+2.21). *Source:* 05 §17.3,
  `m5_seed42_obs_seen_unseen.csv`, `m5_seed42_obs_extra_flips.csv`. *Status:* confirmed (2026-12-06).

### Section 18: M4 consistency training (notebook 05; done)

- **F18.1 Method:** each training step uses a comment and its re-spelled copy: loss = cross-entropy
  on both + lambda x KL(p_original || p_copy), with no gradient through p_original; comments without
  a copy use cross-entropy only. The copies are exactly the Section 9 augmentation copies (22,778 of
  29,879 train comments, rules generator), so M4 differs from augmentation only in the loss
  (batches of 36 originals + their copies: 63.4 rows and 830 steps per epoch vs 64 and 823; same
  FastText, BiLSTM setting and class weights). Fair tests: random, attested and the attested part
  of targeted noise (comments with any multi-change re-spelling keep their clean prediction: 2,036
  of 4,604 targeted comment-runs kept; 0.9% / 1.5% of words at 50% / 100%); rules-based noise
  (multi-change, calib, calib2, full targeted) is a weaker test. *Source:* 05 §18.1-18.2.
  *Status:* confirmed (approved 2026-12-07).
- **F18.2 Lambda chosen on val (seed 42): 0.5.** Clean val macro-F1 0.7565 / 0.7594 / 0.7595 for
  lambda 0.5 / 1 / 2 (original 0.7665, augmented 0.7650); all within 0.005 of the best, and 0.5 has
  the smallest mean val drop (0.0229 / 0.0244 / 0.0239; original 0.0246, augmented 0.0253). No run
  collapsed (lowest train cross-entropy 0.424-0.461); 4.0-5.6 min per run (7-10 epochs). Seeds
  43 and 44: best val 0.7638 and 0.7677. *Source:* 05 §18.1, `m4_lambda_choice_val.csv`,
  `m4_bilstm_collapse_check.csv`, `m4_bilstm_training_curves.csv`. *Status:* confirmed (approved 2026-12-07).
- **F18.3 Consistency training makes the BiLSTM more accurate:** clean test macro-F1 0.7605 ±
  0.0045 vs 0.7543 ± 0.0051 for the original (+0.0063 [+0.0007, +0.0119]; threshold matched
  +0.0064 [+0.0008, +0.0122]) and 0.7570 for the augmented BiLSTM (+0.0035 [-0.0032, +0.0097]). It
  predicts less hate (27.7% vs 29.1% of test) with higher hate precision (0.668 vs 0.646). On val
  (seed 42) it was lower than the original (0.7565 vs 0.7665). *Source:* 05 §18.2,
  `m4_bilstm_clean.csv`, `m4_bilstm_summary.csv`. *Status:* confirmed (approved 2026-12-07).
- **F18.4 ...but not more robust than the original:** no noise type shows a significant gain, at
  threshold 0.5 or threshold matched (e.g. random 50%: +0.0017 [-0.0034, +0.0066]; attested 25%:
  -0.0015 [-0.0043, +0.0012]; targeted attested part 100%: +0.0004 [-0.0028, +0.0035], matched
  -0.0023 [-0.0053, +0.0009]); it is slightly less robust on control 100% (+0.0027 [+0.0004,
  +0.0050]). It flips fewer predictions (random 50%: 9.1% vs 9.8%), in both directions, but its
  macro-F1 drop is not smaller (0.0337 vs 0.0320). *Source:* 05 §18.2, `m4_bilstm_vs_reference.csv`,
  `m4_bilstm_summary.csv`, `m4_bilstm_drops.csv`. *Status:* confirmed (approved 2026-12-07).
- **F18.5 Compared with augmentation (same copies, different loss):** at threshold 0.5 the
  consistency BiLSTM is less robust than the augmented one on targeted noise (100%: +0.0132
  [+0.0087, +0.0180]), its attested part (100%: +0.0057 [+0.0025, +0.0092]) and multi-change 50%
  (+0.0063 [+0.0006, +0.0118]). With threshold matching only multi-change 50% remains (+0.0054
  [+0.0003, +0.0103]; targeted 100%: +0.0017 [-0.0032, +0.0063]), because augmentation's targeted
  gain over the original also disappears with matching (-0.0103 [-0.0150, -0.0058] at 0.5, -0.0039
  [-0.0087, +0.0008] matched; as in F12.8). *Source:* `m4_bilstm_vs_reference.csv`,
  `m4_bilstm_thresholds.csv`. *Status:* confirmed (approved 2026-12-07).
- **F18.6 Success rule for the BiLSTM: fails** (0 of 3 fair types significant vs the original and
  vs the augmented model, at 0.5 and threshold matched; clean check passes). XLM-R: F18.11.
  *Source:* `m4_bilstm_success.csv`. *Status:* confirmed (approved 2026-12-07).
- **F18.7 XLM-R runs (lambda 1.0, fixed in advance):** batches of 9 originals + their copies (15.9
  rows and 3,320 steps per epoch vs 16 and 3,292 for the augmented XLM-R), schedule B, class
  weights from the augmented labels. No run collapsed (lowest train cross-entropy 0.386 / 0.389 /
  0.451 for seeds 42 / 43 / 44); 60.0 / 60.5 / 45.1 min (4 / 4 / 3 epochs), in low-RAM mode (2.0-3.5
  GB free). Pre-registered check: seed 42 clean val 0.7761 vs 0.7737 for the original (passes, so
  seeds 43 and 44 were trained). Clean val 0.7761 / 0.7783 / 0.7693 (original 0.7737 / 0.7767 /
  0.7624; augmented 0.7662 / 0.7793 / 0.7681); mean val drop 0.0274 / 0.0322 / 0.0306 (original
  0.0302 / 0.0352 / 0.0374; augmented 0.0270 / 0.0386 / 0.0294). *Source:* 05 §18.3, `m4_xlmr_val.csv`,
  `m4_xlmr_training_curves.csv`, `m4_xlmr_history_l1_seed{42,43,44}.csv`. *Status:* confirmed (approved 2026-12-07).
- **F18.8 Consistency XLM-R is at least as accurate as the original:** clean test 0.7753 ± 0.0068
  vs 0.7703 ± 0.0036 (+0.0049 [-0.0011, +0.0109]; threshold matched +0.0063 [+0.0003, +0.0128]) and
  vs 0.7677 for the augmented XLM-R (+0.0076 [+0.0009, +0.0140]). It predicts slightly less hate
  (28.4% vs 29.2%) with higher hate precision (0.681 vs 0.665; augmented 0.643). Per seed: 0.7817 /
  0.7759 / 0.7682 vs 0.7733 / 0.7713 / 0.7663. *Source:* 05 §18.4, `m4_xlmr_clean.csv`,
  `m4_xlmr_summary.csv`. *Status:* confirmed (approved 2026-12-07).
- **F18.9 ...and more robust than the original only on the attested part of key-word noise:**
  targeted attested part 50%: -0.0026 [-0.0047, -0.0007] (matched -0.0026 [-0.0045, -0.0007]);
  100%: -0.0036 [-0.0068, -0.0002] (matched -0.0045 [-0.0078, -0.0012]). Not on random (50%:
  -0.0027 [-0.0084, +0.0030]; matched -0.0045 [-0.0103, +0.0014]) or attested noise (50%: -0.0024
  [-0.0062, +0.0016]; matched -0.0029 [-0.0069, +0.0008]). Weaker (rules-based) tests: full targeted
  100% -0.0062 [-0.0110, -0.0014] (matched -0.0105 [-0.0155, -0.0059]), multi-change 50% -0.0056
  [-0.0111, -0.0002], calib 25% -0.0039 [-0.0079, -0.0002]; calib2 not significant. It flips fewer
  predictions (random 50%: 9.7% vs 11.0%), mostly fewer non-hate -> hate flips (2.6% vs 3.7%; hate
  -> non-hate 7.1% vs 7.2%), so its hate recall drop is not smaller on random noise (0.116 vs 0.107).
  *Source:* `m4_xlmr_vs_reference.csv`, `m4_xlmr_summary.csv`. *Status:* confirmed (approved 2026-12-07).
- **F18.10 Compared with augmentation (same copies, different loss), XLM-R:** consistency is never
  significantly more robust; it is less robust on attested 50% (+0.0044 [+0.0003, +0.0085]; matched
  25% +0.0036 [+0.0009, +0.0064], 50% +0.0041 [+0.0003, +0.0086]) and, at threshold 0.5 only, on
  targeted noise (100%: +0.0073 [+0.0023, +0.0121]; matched -0.0014 [-0.0067, +0.0035]). In the same
  evaluation the augmented XLM-R is more robust than the original on attested (50%: -0.0068
  [-0.0112, -0.0024]), calib, targeted and its attested part (100%: -0.0066 [-0.0104, -0.0026];
  matched -0.0053 [-0.0090, -0.0010]), with clean -0.0026 [-0.0093, +0.0044]. Observation only:
  with M4's fair types (random, attested, targeted attested part) the augmented XLM-R has 2
  significant types and a clean loss within 0.005; Section 9 was judged with a different fair-type
  set, before the success rule existed (all four models checked post-hoc in F18.14). *Source:*
  `m4_xlmr_vs_reference.csv`, `m4_xlmr_clean.csv`.
  *Status:* confirmed (approved 2026-12-07).
- **F18.11 Success rule for XLM-R: fails** (1 of 3 fair types vs the original: targeted attested
  part, at 0.5 and threshold matched; 0 of 3 vs the augmented model; clean check passes). M4 fails
  for both models. *Source:* `m4_xlmr_success.csv`, `m4_bilstm_success.csv`. *Status:* confirmed (approved 2026-12-07).
- **F18.12 Mechanism test (Section 8 seen vs unseen, XLM-R, mean over 3 seeds):** extra flips on
  comments with an unseen spelling (has unseen minus all seen) are slightly smaller for consistency
  training in 7 of 8 settings, but on the fair random sets every CI includes 0 (consistency minus
  original: random 25% -0.32 [-1.35, +0.72], 50% -0.76 [-2.20, +0.61] points; one changed word
  -0.62 and -0.85, CIs include 0). Only rules 50% (a weaker test: the copies come from the rules
  generator) has a CI below 0 (-1.00 [-2.02, -0.04]). Consistency minus augmented: every CI
  includes 0. *Source:* 05 §18.5, `m4_xlmr_seen_unseen.csv`, `m4_xlmr_extra_flips.csv`.
  *Status:* confirmed (approved 2026-12-07).
- **F18.13 M10 rule (written before the XLM-R results; PLAN.md):** M10 is built for a model only if
  M1 and M4 both show some gain (at least one fair type significantly more robust than the original,
  clean not lower by more than 0.005, at threshold 0.5 or matched). BiLSTM: M1 yes (targeted;
  matched also attested), M4 no, so no M10. XLM-R: M1 yes, only in the threshold-matched version
  (targeted, clean -0.0045, seed 43 collapsed), M4 yes (targeted attested part), so **M10 will be
  built for XLM-R only** (models pcons_xlmr_*; not started). Both XLM-R gains are limited to
  key-word noise and the M1 one is close to the clean limit (C23). 68 rows in
  `method_comparison.csv` (method M4_consistency: BiLSTM and XLM-R, threshold 0.5 and matched).
  *Source:* 05 §18.5, `m10_decision.csv`, `method_comparison.csv`. *Status:* confirmed (approved 2026-12-07).
- **F18.14 Post-hoc check (no training): the Section 9 augmented models with the Phase 2b success
  rule and M4's fair types** (random, attested, targeted attested part; each augmented model vs the
  original of the same seed; threshold 0.5 and matched to the original's val hate rate).
  - **Word TF-IDF: passes** (random 25%: -0.0080 [-0.0149, -0.0007], matched -0.0087 [-0.0155,
    -0.0016]; targeted attested part 100%: -0.0082 [-0.0138, -0.0029]; clean +0.0024 [-0.0064,
    +0.0104], matched -0.0007).
  - **XLM-R: passes** (attested 50%: -0.0068 [-0.0112, -0.0024], matched -0.0071; targeted attested
    part 100%: -0.0066 [-0.0104, -0.0026], matched -0.0053 [-0.0090, -0.0010]; clean -0.0026
    [-0.0093, +0.0044], matched -0.0002). Random is not significant (50%: -0.0057 [-0.0116,
    +0.0004]). Its hate precision is lower (0.643 vs 0.665 at 0.5; 0.656 matched).
  - Char TF-IDF: 0 fair types (fails). BiLSTM: 1 at threshold 0.5 (targeted attested part), 0
    matched (fails). No augmented model is significantly worse on a fair type.
  - The gains are small (at most 0.010) and this is post-hoc: the rule and the fair types were
    fixed after the Section 9 results were known (C24). 136 rows in `method_comparison.csv`
    (method augmentation_posthoc, column note "post-hoc ..."). *Source:* 05 §18.6,
    `posthoc_aug_success.csv`, `posthoc_aug_vs_original.csv`, `posthoc_aug_clean.csv`,
    `posthoc_aug_summary.csv`. *Status:* confirmed (approved 2026-12-07).

### Section 19: M10 phonetic-consistency training for XLM-R (notebook 05; done)

- **F19.1 Design (pre-registered in PLAN.md on 2026-12-07, before any M10 training):** XLM-R
  fine-tuned on each train comment with two partner views, its K2 phonetic-key version (24,453
  comments where the key changes the text) and its Section 9 re-spelled copy (22,778); loss =
  class-weighted cross-entropy on all rows + lambda x KL(original || view), original detached;
  lambda 1.0, no search; 6 originals + their views per batch (77,110 rows per epoch); normal
  (unkeyed) text at val and test time; Section 6 schedule B. *Source:* 05 §19.1,
  `m10_xlmr_val.csv`. *Status:* confirmed (approved 2026-12-07).
- **F19.2 Training and val:** no run collapsed (min train cross-entropy 0.4099 / 0.4025 / 0.4049
  for seeds 42 / 43 / 44), no crash, 4 epochs each, 90.4 / 88.6 / 88.7 min. Seed 42 clean val
  0.7794 vs original 0.7737, so the rule gave "passed" and seeds 43 and 44 were trained. Clean
  val 0.7794 / 0.7840 / 0.7786 vs original 0.7737 / 0.7767 / 0.7624; mean val drop 0.0258 /
  0.0316 / 0.0245 vs 0.0302 / 0.0352 / 0.0374. *Source:* `m10_xlmr_val.csv`,
  `m10_xlmr_training_curves.csv`. *Status:* confirmed (approved 2026-12-07).
- **F19.3 Clean test: more accurate.** 0.7860 ± 0.0064 vs original 0.7703: +0.0157 [+0.0081,
  +0.0225]; threshold matched 0.7868, +0.0165 [+0.0095, +0.0231]; vs M4 consistency 0.7753:
  +0.0108 [+0.0040, +0.0168] (matched +0.0102 [+0.0038, +0.0159]). Every seed is above its
  original (0.7807 / 0.7931 / 0.7842 vs 0.7733 / 0.7713 / 0.7663). Hate precision 0.696 vs
  0.665, hate recall 0.691 vs 0.682, predicted hate 28.3% vs 29.2%. As a single model it equals
  the all-four ensemble (0.7860 vs 0.7857; not paired-tested). *Source:* `m10_xlmr_clean.csv`,
  `m10_xlmr_summary.csv`, `method_comparison.csv`. *Status:* confirmed (approved 2026-12-07).
- **F19.4 Robustness vs the original: only key-word noise.** Significant on the targeted attested
  part (50%: -0.0034 [-0.0061, -0.0010]; 100%: -0.0055 [-0.0098, -0.0012]; matched -0.0041
  [-0.0069, -0.0015] and -0.0070 [-0.0113, -0.0027]) and on targeted noise (weaker test; 100%:
  -0.0092 [-0.0150, -0.0034], matched -0.0153 [-0.0207, -0.0093]). Not significant on random
  (50%: -0.0018 [-0.0076, +0.0037]), attested (50%: -0.0026 [-0.0068, +0.0015]), multi-change
  (50%: -0.0037 [-0.0098, +0.0022]), calib or calib2; never significantly worse. Targeted 100%:
  hate recall drop 0.089 vs 0.119 (matched 0.078), flips 4.6% vs 6.1%, mostly fewer hate to
  non-hate flips (4.3% vs 5.6%). Random 50%: drop 0.040 vs 0.042, hate recall drop 0.103 vs
  0.107, flips 9.5% vs 11.0%. *Source:* `m10_xlmr_vs_reference.csv`, `m10_xlmr_summary.csv`,
  `m10_xlmr_drops.csv`. *Status:* confirmed (approved 2026-12-07).
- **F19.5 Vs M4 consistency: no robustness difference.** At threshold 0.5 every CI includes 0
  (targeted 100%: -0.0030 [-0.0075, +0.0018]); threshold matched, only targeted 100% is
  significant (-0.0048 [-0.0093, -0.0003]). Adding the key view raised clean accuracy over M4, not
  robustness. *Source:* `m10_xlmr_vs_reference.csv`. *Status:* confirmed (approved 2026-12-07).
- **F19.6 Success rule: fails** (1 of 3 fair types vs the original, the targeted attested part, at
  0.5 and threshold matched; 0 of 3 vs M4; clean check passes). *Source:* `m10_xlmr_success.csv`.
  *Status:* confirmed (approved 2026-12-07).
- **F19.7 Mechanism test (Section 8 seen vs unseen, mean over 3 seeds):** extra flips on comments
  with an unseen spelling, M10 minus original, on the fair random sets: 25% -0.45 [-1.57, +0.62],
  50% +0.67 [-0.86, +2.27] points; one changed word -0.98 [-2.15, +0.31] and -0.33 [-2.08,
  +1.48]: every CI includes 0. M10 minus M4: random 50% +1.43 [+0.14, +2.78] (more extra flips
  than M4), all others include 0. Only rules 50% (a weaker test) vs the original has a CI below 0
  (-1.00 [-1.99, -0.01]). The phonetic view does not reduce XLM-R's extra flips on unseen
  spellings. *Source:* 05 §19.3, `m10_xlmr_seen_unseen.csv`, `m10_xlmr_extra_flips.csv`.
  *Status:* confirmed (approved 2026-12-07).
- **F19.8 Method comparison rows:** 34 rows in `method_comparison.csv` (method
  M10_phonetic_consistency, threshold 0.5 and matched, 3 seeds, no collapsed run excluded, empty
  note = method result). *Status:* confirmed (approved 2026-12-07).
- **F19.9 Ablation (lambda 0), design and training:** XLM-R trained on exactly the same views,
  batches, class weights and seeds as M10 with lambda 0 (cross-entropy only, no KL term);
  pre-registered in PLAN.md on 2026-12-07 before training; new models pcons0_xlmr_base_seed42/43/44.
  No run collapsed (min train cross-entropy 0.4384 / 0.4895 / 0.4412), no crash, 4 / 3 / 4 epochs,
  110.6 / 70.9 / 97.0 min. Clean val 0.7764 / 0.7768 / 0.7755 (M10: 0.7794 / 0.7840 / 0.7786); mean
  val drop 0.0335 / 0.0319 / 0.0282 (M10: 0.0258 / 0.0316 / 0.0245). Seed 42 clean test vs M10 seed
  42: -0.0004 [-0.009, +0.008] (recorded only; the rule gave 3 seeds in every case but collapse).
  *Source:* 05 §19.4, `m10_ablation_val.csv`, `m10_ablation_seed42.csv`,
  `m10_ablation_history_seed{42,43,44}.csv`. *Status:* confirmed (approved 2026-12-07).
- **F19.10 Clean test: most of M10's gain comes without the consistency term.** Ablation 0.7819 vs
  original 0.7703: +0.0116 [+0.0044, +0.0186] (threshold matched 0.7798, +0.0095 [+0.0028,
  +0.0161]). M10 vs ablation: +0.0041 [-0.0015, +0.0096] at threshold 0.5; +0.0070 [+0.0014,
  +0.0126] threshold matched. About three quarters of M10's clean gain at 0.5 (0.012 of 0.016) is
  reached by training on the same views without the consistency term. *Source:*
  `m10_ablation_clean.csv`. *Status:* confirmed (approved 2026-12-07).
- **F19.11 Hate precision and recall (clean test):** precision ablation 0.6956 vs M10 0.6958
  (M10 minus ablation +0.0002 [-0.0101, +0.0090]); ablation minus original +0.0312 [+0.0199,
  +0.0426]. Threshold matched: M10 minus ablation +0.0076 [-0.0015, +0.0162], ablation minus
  original +0.0104 [-0.0001, +0.0212]. Hate recall, M10 minus ablation: +0.0119 [+0.0006, +0.0227]
  (matched +0.0132 [+0.0028, +0.0231]). The precision gain comes from the extra views; the
  consistency term adds hate recall. *Source:* `m10_ablation_precision.csv`. *Status:* confirmed (approved 2026-12-07).
- **F19.12 Robustness: the consistency term adds key-word robustness.** M10 vs ablation at
  threshold 0.5: more robust on targeted 100% (-0.0067 [-0.0120, -0.0014]) and the targeted
  attested part 100% (-0.0038 [-0.0076, -0.0002]), and on rules-based weaker tests (multi-change
  50% -0.0075 [-0.0129, -0.0028]; calib 50% -0.0093; calib2 50% -0.0075); not on random (50%:
  -0.0052 [-0.0107, +0.0002]) or attested. Threshold matched: only targeted 100% (-0.0050 [-0.0092,
  -0.0006]). Ablation vs original: at 0.5 never more robust (less robust on multi-change 25%,
  +0.0051 [+0.0006, +0.0098]); threshold matched, more robust on targeted (100%: -0.0103 [-0.0156,
  -0.0054]) and the attested part (100%: -0.0064 [-0.0099, -0.0030]), not on random or attested.
  Targeted 100% hate recall drop: original 0.119, ablation 0.105, M10 0.089. *Source:*
  `m10_ablation_vs_reference.csv`, `m10_ablation_summary.csv`. *Status:* confirmed (approved 2026-12-07).
- **F19.13 Pre-registered reading (PLAN.md):** clean macro-F1: "from the extra views" at 0.5,
  "consistency term adds" threshold matched; hate precision: "from the extra views" at 0.5,
  "unclear" matched; key-word robustness: "consistency term adds" (0.5: targeted and attested part
  100%; matched: targeted 100%). Answer: M10's clean and precision gain comes mostly from training
  on the extra keyed and re-spelled views; the consistency term adds a smaller clean gain
  (significant only threshold matched), hate recall and key-word robustness. 34 rows in
  `method_comparison.csv` (method M10_ablation_lambda0). *Source:* `m10_ablation_reading.csv`.
  *Status:* confirmed (approved 2026-12-07).
- **F19.14 For XLM-R, phonetic-key views help as TRAINING data but hurt as INPUT.** As extra
  training views next to the normal text (M10 ablation, lambda 0; normal text at test time): clean
  macro-F1 +0.012 [+0.004, +0.019] and hate precision +0.031 [+0.020, +0.043] vs the original
  (F19.10-F19.11). As the model's input (M1: keyed text at training and test time): clean -0.009
  [-0.018, -0.001] at threshold 0.5 (threshold matched -0.005 [-0.013, +0.004]), lower hate
  precision (0.636 vs 0.662, not paired-tested), and 1 of 3 fine-tuning runs collapsed
  (F16.11-F16.12). Limits: the ablation also trains on the Section 9 copies, so its gain is not
  from the keyed views alone (the Section 9 augmented XLM-R, copies only: -0.003 [-0.009, +0.004],
  F18.14; a hint, not a controlled comparison); the M1 comparison uses seeds 42 and 44 only.
  *Source:* `m10_ablation_clean.csv`, `m10_ablation_precision.csv`, `m1_xlmr_clean.csv`,
  `m1_xlmr_summary.csv`, `posthoc_aug_clean.csv`. *Status:* draft (2026-12-07).

### Phase 2b summary (Sections 15-19)

Clean = clean test macro-F1 change vs the original model [95% CI] (M0: vs its best member). Fair
types: M0, M1, M5 were judged on 5 (random, attested, multi-change, calib2, targeted); M4, M10 and
the post-hoc check on 3 (random, attested, targeted attested part), because their training copies
come from the rules generator. Success rule: significant on >= 2 fair types, clean not lower by
> 0.005. "0.5 / matched" = threshold 0.5 / threshold matched.

| Method | Model | Clean | Fair types significant (0.5 / matched) | Success rule | Main caveat |
|---|---|---|---|---|---|
| M0 ensemble | char TF-IDF + XLM-R | +0.012 [+0.006, +0.018] | 0 / 0 | fails | drops fall between the members' drops |
| M0 ensemble | all four | +0.015 [+0.009, +0.022] | 0 / 1 (targeted) | fails | accuracy, not robustness |
| M1 phonetic key (K2) | word TF-IDF | +0.012 [+0.004, +0.021] | 1 / 1 (targeted) | fails | K2.5 (not chosen on val) passes on test (C19) |
| M1 phonetic key (K2) | char TF-IDF | -0.002 [-0.012, +0.007] | 0 / 0 | fails | key adds little to char n-grams |
| M1 phonetic key (K2) | BiLSTM | +0.011 [+0.003, +0.018] | 1 / 2 (attested, targeted) | passes (matched only) | narrow pass |
| M1 phonetic key (K2) | XLM-R | -0.009 [-0.018, -0.001] | 3 / 1 (targeted) | fails (clean loss at 0.5) | seed 43 collapsed; 2 seeds |
| M5 subword regularization | XLM-R | -0.026 [-0.039, -0.013] (seed 42) | 3 / 1 (observation only) | fails on val (clean val -0.037) | 2 of 3 runs collapsed |
| M4 consistency | BiLSTM | +0.006 [+0.001, +0.012] | 0 / 0 | fails | fewer flips, no smaller drop |
| M4 consistency | XLM-R | +0.005 [-0.001, +0.011] | 1 / 1 (targeted attested part) | fails | one low-power fair type (C22) |
| M10 phonetic consistency | XLM-R | +0.016 [+0.008, +0.023] | 1 / 1 (targeted attested part) | fails | clean gain mostly from the extra views (F19.13) |
| M10 ablation (lambda 0) | XLM-R | +0.012 [+0.004, +0.019] | 0 / 1 (targeted attested part) | not judged (ablation) | same views as M10, no consistency term |
| Augmentation (post-hoc) | word TF-IDF | +0.002 [-0.006, +0.010] | 2 / 2 (random, targeted attested part) | passes (post-hoc) | rule fixed after Section 9 (C24) |
| Augmentation (post-hoc) | char TF-IDF | +0.002 [-0.005, +0.008] | 0 / 0 | fails | post-hoc (C24) |
| Augmentation (post-hoc) | BiLSTM | +0.003 [-0.004, +0.009] | 1 / 0 | fails | gain from predicting more hate (F9.4) |
| Augmentation (post-hoc) | XLM-R | -0.003 [-0.009, +0.004] | 2 / 2 (attested, targeted attested part) | passes (post-hoc) | lower hate precision (0.643 vs 0.665) |

- **No pre-registered method gives broad robustness.** Only the keyed BiLSTM passes the success rule
  (narrowly, threshold matched); post-hoc, plain augmentation passes for word TF-IDF and XLM-R. No
  method is significantly more robust on both random and attested noise.
- **Accuracy is easier to gain than robustness.** Ensembles (+0.015), M4 (+0.005 to +0.006) and M10
  (+0.016) raise clean macro-F1 without a smaller drop; the M10 ablation shows that much of this
  comes from training on more views, not from the method's own mechanism.
- **Where methods help, it is key-word noise.** Almost every significant robustness gain is on
  targeted noise or its attested part (M1, M4, M10, augmentation), the noise that hurts most
  (headline 2); the consistency term adds robustness there (F19.12).
- **Where the spelling knowledge enters matters.** A phonetic key as input helps models trained from
  scratch (word TF-IDF, BiLSTM) but costs the pretrained XLM-R accuracy and stability, likely because
  its pretrained subwords expect normal text; as extra training data the same keyed views help it
  (F19.14). Changing XLM-R's tokenization (M5) also cost accuracy and stability.
- **Read with care:** many comparisons, some single-type gains with low power (C22), one post-hoc
  check (C24); only patterns that repeat across noise types and seeds are trusted.
  *Source:* `m0_success.csv`, `m0_clean.csv`, `m1_success.csv`, `m1_clean.csv`, `m1_k25_success.csv`,
  `m1_xlmr_success.csv`, `m1_xlmr_clean.csv`, `m5_seed42_obs_success.csv`, `m5_seed42_obs_clean.csv`,
  `m4_bilstm_success.csv`, `m4_bilstm_clean.csv`, `m4_xlmr_success.csv`, `m4_xlmr_clean.csv`,
  `m10_xlmr_success.csv`, `m10_xlmr_clean.csv`, `m10_ablation_clean.csv`, `m10_ablation_vs_reference.csv`,
  `posthoc_aug_success.csv`, `posthoc_aug_clean.csv`. *Status:* draft (2026-12-07).

### Section 20: TB-OLID, the second dataset (notebook 06; Phase 3 Stage 1, no training; approved)
- **F20.1 Source and splits:** TB-OLID (Raihan et al. 2023), GitHub LanguageTechnologyLab/TB-OLID,
  license AGPL-3.0 (C27). 5,000 comments in an official train (4,000) and test (1,000) file, no
  validation file; validation = 500 comments of the train file, stratified by label (seed 42):
  train 3,500 / val 500 / test 1,000 (ids in `data/processed/tbolid_split_ids.csv`, not tracked).
  *Source:* 06 §20.1, §20.4, `tbolid_class_balance.csv`. *Status:* confirmed (Stage 1, approved 2026-12-07).
- **F20.2 Labels:** `offensive_gold` O / N (our Label = 1 for O): offensive 48.86% (train), 48.80%
  (val), 42.70% (test), vs 28.43% hate in every BanTH split. `target_gold` for offensive comments:
  individual 50.1%, group 40.1%, untargeted 9.9%. `code_mixed_gold` T (transliterated) / C
  (code-mixed): offensive rate 52.1% vs 41.2%. One non-offensive comment has a target; one label
  code had a stray space (removed). *Source:* `tbolid_label_counts.csv`, `tbolid_label_comparison.csv`.
  *Status:* confirmed (Stage 1, approved 2026-12-07).
- **F20.3 Script and text quality:** 100% of letters are Latin; 1 comment has Bangla script (in a
  hashtag) and there is no Bangla-script column, so attested noise cannot be built from TB-OLID
  itself. 162 comments (124 train, 38 test) contain "???" runs, most likely lost emoji or Bangla
  characters; only 6 comments have an emoji (BanTH train: 4,632). Words per comment: mean 13.2
  (train) and 15.1 (test) vs 10.2 and 10.0 in BanTH. *Source:* `tbolid_text_quality.csv`.
  *Status:* confirmed (Stage 1, approved 2026-12-07).
- **F20.4 Cleaning, duplicates, overlap:** the same `clean_text()` as BanTH changes 86.9% of the
  texts, 86.6% only by case or spaces; 31 comments had an @mention, 1 a URL, none became empty.
  1 duplicate text (test), no text in two splits, 0 texts shared with BanTH (also after removing
  punctuation). *Source:* `tbolid_overlap.csv`. *Status:* confirmed (Stage 1, approved 2026-12-07).
- **F20.5 Words shared with BanTH:** 89.5% of TB-OLID test word tokens (3+ letters) occur in BanTH
  train (BanTH test: 89.9%), and 50.9% have a BanTH attested spelling pair (BanTH test: 49.2%), so
  the BanTH attested pairs can re-spell TB-OLID text about as often as BanTH text. TB-OLID train
  gives 537 key-word candidates (at least 10 comments), 302 with offensive log-odds > 0 and 68 above
  1 (BanTH used the top 300). *Source:* `tbolid_vocab_overlap.csv`, `tbolid_keyword_candidates.csv`.
  *Status:* confirmed (Stage 1, approved 2026-12-07).

### Section 21: In-domain models on TB-OLID (notebook 06; Phase 3 Stage 2)
- **F21.1 Training:** the 4 models trained on TB-OLID train (3,500) with the BanTH settings
  unchanged (user decision): TF-IDF C chosen on TB-OLID val (C = 3 for word and char; val 0.729 /
  0.779); FastText on TB-OLID train only (3,383 words in its vocabulary); BiLSTM 15 epochs,
  patience 3 (stopped after 8 / 6 / 6 epochs); XLM-R schedule B (at most 4 epochs, patience 1).
  No run collapsed (lowest train loss 0.49-0.61) and no run crashed. All 3 XLM-R runs had their
  best val epoch at the 4-epoch cap (val 0.731 / 0.730 / 0.737), so XLM-R is probably
  under-trained here (C30; tested in Section 24: longer training does not help, F24.3). *Source:* 06 §21.1-21.4, `tbolid_tfidf_tuning_val.csv`,
  `tbolid_collapse_check.csv`, `tbolid_bilstm_history_seed*.csv`, `tbolid_xlmr_history_seed*.csv`.
  *Status:* confirmed (approved 2026-12-07).
- **F21.2 Clean test:** macro-F1 char TF-IDF 0.722, word TF-IDF 0.709, XLM-R 0.690 ± 0.004,
  BiLSTM 0.644 ± 0.004; ROC-AUC 0.815 / 0.776 / 0.764 / 0.712. Char TF-IDF is better than XLM-R
  (+0.032 [0.007, 0.056]); the BiLSTM is worse (-0.046 [-0.075, -0.015]); word vs XLM-R and char vs
  word are not significant. All models predict fewer offensive comments (28.1-38.7%) than the test
  set has (42.7%; train 48.9%): offensive recall 0.53-0.62, precision 0.61-0.81. *Source:*
  `tbolid_model_scores.csv`, `tbolid_scores_seeds.csv`, `tbolid_model_pairwise.csv`,
  `figures/tbolid_confusion_matrices.png`. *Status:* confirmed (approved 2026-12-07).
- **F21.3 TB-OLID paper baselines:** Raihan et al. 2023, Table 3 ("F1-score", type not stated,
  same 1,000-comment test file): fBERT 0.72, HateBERT 0.72, BERT 0.71, m-BERT 0.69, GPT 3.5 0.64,
  majority class 0.57, Perspective API 0.51, Bangla-BERT 0.42, XLM-R 0.41, RoBERTa 0.41. The
  majority class has accuracy 0.573, macro-F1 0.364 and weighted F1 0.418 on this test set, so the
  paper's F1 behaves like accuracy for that row. Our accuracies: char 0.746, word 0.720, XLM-R 0.707,
  BiLSTM 0.658 (C32: not directly comparable). *Source:* `tbolid_paper_baselines.csv`.
  *Status:* confirmed (approved 2026-12-07).

### Section 22: Spelling noise on TB-OLID (notebook 06; Phase 3 Stage 3)
- **F22.1 Noise sets:** the BanTH/Dakshina generators applied unchanged (Dakshina rules, BanTH
  English skip list, BanTH real letter-change target, calib2 with BanTH train letter triples):
  random, rules, multi-change, calib2 (testing only) and lexicon (real BanTH spellings applied to
  TB-OLID) at 25/50%; targeted + matched control at 50/100% for the top 68, 100 and 300 key words;
  3 perturbation seeds, 66 sets (data/processed/noisy/tbolid/, not tracked). At 50%: 46.4-46.6% of
  words changed (lexicon 25.3%: a BanTH spelling exists for 54.6% of the chosen words); letters
  per changed word: random 1.25, rules 1.10, multi 1.58, calib2 1.57, lexicon 1.09. Targeted 100%
  changes 5.46% of words in 36.3% of comments; 52.1% of the re-spellings are attested BanTH
  spellings. *Source:* `tbolid_noise_overview.csv`. *Status:* confirmed (approved 2026-12-07).
- **F22.2 Key words:** top 100 TB-OLID train words by offensive log-odds (at least 10 comments;
  log-odds 0.741 or more; the least frequent has 10 comments); 4 are on the English skip list, so
  96 can be changed, 44 of them with a BanTH attested spelling. Overlap with BanTH's key words: 33
  of the 100 are in BanTH's top 300 (17 in its top 100); top 68: 31; top 300: 34. *Source:*
  `tbolid_keywords_train.csv`, `tbolid_keyword_overlap.csv`. *Status:* confirmed (approved 2026-12-07).
- **F22.3 Key-word noise is again the most damaging:** targeted 100% (5.5% of words) costs
  macro-F1 0.070 (word), 0.043 (char), 0.037 (BiLSTM), 0.034 (XLM-R) and offensive recall 0.177 /
  0.097 / 0.095 / 0.080; the matched control costs at most 0.006. Targeted minus control is
  significant for all 4 models at 50% and 100% (100%: +0.028 to +0.068), and also with 68 and 300
  key words (300 at 100%: +0.037 to +0.107; recall drop up to 0.309 for word TF-IDF). Random 50%
  (46% of words) costs 0.026-0.055. *Source:* `tbolid_indomain_drops.csv`,
  `tbolid_indomain_summary.csv`, `tbolid_targeted_vs_control.csv`. *Status:* confirmed (approved 2026-12-07).
- **F22.4 Model ranking under noise:** word TF-IDF is the least robust to key words (vs XLM-R
  targeted 100%: +0.035 [0.015, 0.054]; also 50%, 68 and 300); char TF-IDF is never significantly
  less robust than XLM-R except targeted-300 at 100% (+0.023 [0.001, 0.043]); the BiLSTM is more
  robust than XLM-R on random, rules, multi-change and calib2 at 25% (e.g. random -0.014 [-0.028,
  -0.001]) and multi-change at 50%, but has the lowest clean score. XLM-R predicts MORE offensive
  comments under rules, multi-change, calib2 and lexicon noise (offensive recall rises, e.g.
  multi 50% recall drop -0.041). *Source:* `tbolid_indomain_vs_xlmr.csv`, `tbolid_indomain_summary.csv`.
  *Status:* confirmed (approved 2026-12-07).
- **F22.5 Same size of drops as on BanTH:** random 50%: TB-OLID 0.026-0.055 vs BanTH 0.026-0.053;
  multi 50%: 0.025-0.049 vs 0.034-0.049; targeted 100%: 0.034-0.070 vs 0.024-0.051. Real BanTH
  spellings (lexicon on TB-OLID, attested on BanTH) cost at most 0.010 on both. *Source:*
  `tbolid_vs_banth_drops.csv`. *Status:* confirmed (approved 2026-12-07).

### Section 23: Cross-dataset test, BanTH models on TB-OLID (notebook 06; Phase 3 Stage 4)
- **F23.1 Clean TB-OLID:** the saved BanTH models (no retraining) at threshold 0.5 call only
  20.7-25.7% of TB-OLID test comments offensive (true 42.7%): macro-F1 0.682-0.707, offensive
  recall 0.42-0.49, precision 0.81-0.87. Threshold-free scores are as good as in-domain: ROC-AUC
  0.776-0.807 (in-domain 0.712-0.815), PR-AUC 0.760-0.788 (in-domain 0.652-0.790). With the
  threshold matched on TB-OLID val (share of offensive predictions = true val share 48.8%;
  thresholds 0.07-0.33), macro-F1 is 0.704-0.719, the same as the in-domain model for word, char
  and XLM-R (CIs include 0) and better for the BiLSTM (+0.073 [0.039, 0.104]). The label
  difference mostly moves the decision threshold. *Source:* `tbolid_cross_clean.csv`,
  `tbolid_cross_thresholds.csv`, `tbolid_cross_clean_gaps.csv`. *Status:* confirmed (approved 2026-12-07).
- **F23.2 Recall by target:** at threshold 0.5 the BanTH models do not miss individual or
  untargeted offence more than group offence (group 0.39-0.49, individual 0.45-0.51, untargeted
  0.37-0.50; in-domain: group 0.60-0.64, individual 0.51-0.62, untargeted 0.40-0.53). The
  expectation in C28 is not supported (Section 3). *Source:* `tbolid_recall_by_target.csv`.
  *Status:* confirmed (approved 2026-12-07).
- **F23.3 Key-word noise also hurts the BanTH models:** targeted 100% minus control at 0.5:
  +0.032 (char) to +0.062 (word), all significant; with the matched threshold smaller (+0.007 to
  +0.019; significant for char, BiLSTM and XLM-R). *Source:* `tbolid_cross_targeted_vs_control.csv`.
  *Status:* confirmed (approved 2026-12-07).
- **F23.4 BanTH models lose less to TB-OLID's key words:** with the matched threshold, every
  BanTH model drops less than the same model trained on TB-OLID under targeted 100% (word -0.051
  [-0.074, -0.029], char -0.032, BiLSTM -0.020, XLM-R -0.014 [-0.028, -0.000]; also with 68 and 300
  key words). Only 33 of the 100 TB-OLID key words are BanTH key words (F22.2), so a model
  trained elsewhere leans less on them: key-word fragility is tied to the training data's own
  key words. At threshold 0.5 the BanTH XLM-R is LESS robust (+0.016 [0.000, 0.032]). *Source:*
  `tbolid_cross_vs_reference.csv`, `tbolid_cross_drops.csv`. *Status:* confirmed (approved 2026-12-07).
- **F23.5 Other noise:** on random, multi-change and calib2 the BanTH BiLSTM is less robust than
  the TB-OLID BiLSTM at 50% (+0.019 to +0.038, both thresholds); BanTH XLM-R at 0.5 on random 50%
  (+0.019 [0.001, 0.038]); the TF-IDF models show no significant difference. Lexicon noise is a
  weaker test for BanTH models (they saw these spellings) and costs them at most 0.018. *Source:*
  `tbolid_cross_vs_reference.csv`, `tbolid_cross_summary.csv`. *Status:* confirmed (approved 2026-12-07).
- **F23.6 Reverse direction (clean only):** TB-OLID models on the BanTH test set: macro-F1
  0.579-0.638 at 0.5 and 0.599-0.701 with the threshold matched on BanTH val (char best), vs
  0.746-0.770 for the BanTH models. *Source:* `tbolid_reverse_clean.csv`. *Status:* confirmed (approved 2026-12-07).

### Section 24: XLM-R training length on TB-OLID (notebook 06; pre-registered fix of C30)
- **F24.1 Setup and collapse:** schedule over 10 epochs, at most 10, patience 1, all other settings
  unchanged (PLAN.md, pre-registered before training). Seed 42 collapsed: patience 1 stopped it at
  epoch 2 (val 0.386 -> 0.339; min train loss 0.682; 3.4% of val predicted offensive); reported and
  excluded, not replaced. Seeds 43 and 44 trained normally (min train loss 0.484 / 0.537).
  *Source:* `tbolid_xlmr_long_collapse_check.csv`, `tbolid_xlmr_long_history_seed*.csv`.
  *Status:* confirmed (approved 2026-12-07).
- **F24.2 Training-length audit:** no long run hit the 10-epoch cap while improving: seeds 43 / 44
  had their best val at epoch 4 / 3 (0.740 / 0.730) and were stopped by patience at epoch 5 / 4
  (learning rate left at the best epoch: 67% / 78% of the peak). All three 4-epoch runs had stopped
  at their cap while improving (C30). *Source:* `tbolid_xlmr_long_audit.csv`. *Status:* confirmed (approved 2026-12-07).
- **F24.3 Decision and clean test:** mean clean val (non-collapsed seeds) 0.735 vs 0.733 for the
  4-epoch runs, so by the pre-registered rule the long version is the main TB-OLID XLM-R. On clean
  test it is lower: macro-F1 0.672 ± 0.004 vs 0.690 ± 0.004 (-0.018 [-0.035, -0.002]); ROC-AUC
  0.734 vs 0.764. Char TF-IDF minus long XLM-R: +0.050 [0.022, 0.080]; word TF-IDF +0.037 [0.005,
  0.071]; BiLSTM -0.028 [-0.059, +0.005]. Training longer does not close XLM-R's gap on TB-OLID.
  *Source:* `tbolid_xlmr_long_decision.csv`, `tbolid_xlmr_long_scores.csv`, `tbolid_long_pairwise.csv`.
  *Status:* confirmed (approved 2026-12-07).
- **F24.4 Stage 2-4 comparisons with the long XLM-R:** robustness is unchanged: long vs 4-epoch,
  no significant drop gap on random, multi-change, calib2, lexicon or targeted noise. Key words
  still cost 0.034 at 100% (control -0.001; targeted minus control +0.035 [0.022, 0.049]; recall
  drop 0.082). Word TF-IDF is again less robust to key words (+0.035 [0.014, 0.055] at 100%). Drops
  match BanTH XLM-R (random 50%: 0.043 vs 0.042; targeted 100%: 0.034 vs 0.034). *Source:*
  `tbolid_long_indomain_vs_xlmr.csv`, `tbolid_long_targeted_vs_control.csv`,
  `tbolid_long_vs_banth_drops.csv`. *Status:* confirmed (approved 2026-12-07).
- **F24.5 Cross-dataset with the long XLM-R:** the BanTH XLM-R beats it on clean TB-OLID with the
  matched threshold (+0.035 [0.008, 0.062]; at 0.5: +0.023 [-0.007, +0.053]) and loses less to
  key words (matched, targeted 100%: -0.014 [-0.029, -0.000]; 300 key words: -0.025), as in F23.4.
  Recall by target: individual 0.511, group 0.652, untargeted 0.442. Reverse (clean BanTH test):
  0.588 at 0.5, 0.657 matched (4-epoch: 0.579 / 0.658). *Source:* `tbolid_long_cross_clean_gaps.csv`,
  `tbolid_long_cross_vs_reference.csv`, `tbolid_long_recall_by_target.csv`,
  `tbolid_long_reverse_clean.csv`. *Status:* confirmed (approved 2026-12-07).

### Section 25: Robustness methods on TB-OLID, Part 1: augmentation and M1 (notebook 06; Stage 5)
- **F25.1 Training:** augmented train set: 3,500 originals + 2,950 re-spelled copies (2.82 words
  changed per copy); class weights from the augmented labels. No BiLSTM run collapsed (augmented
  val 0.685 / 0.704 / 0.690; keyed val 0.683 / 0.668 / 0.696). Augmented XLM-R (long setup): seed 42
  collapsed (min train loss 0.689, stopped at epoch 2), seeds 43 / 44 val 0.759 / 0.754 (best epoch 4
  / 3, stopped by patience). Keyed word TF-IDF: C = 1 on keyed val (0.742). Targeted attested part:
  770 of 1,743 changed comment-runs keep only attested re-spellings (1.1-1.75% of words).
  *Source:* `tbolid_s5_collapse_check.csv`, `tbolid_aug_xlmr_long_history_seed*.csv`,
  `tbolid_m1_tfidf_tuning_val.csv`. *Status:* confirmed (approved 2026-12-07).
- **F25.2 Augmentation, clean test:** char TF-IDF -0.012 [-0.025, +0.001], word TF-IDF -0.010
  [-0.027, +0.006], BiLSTM +0.005 [-0.008, +0.018], XLM-R (long) +0.036 [0.014, 0.057] (offensive
  precision 0.756 vs 0.666); threshold-matched versions similar (-0.011 to +0.037). *Source:*
  `tbolid_aug_clean.csv`, `tbolid_aug_summary.csv`. *Status:* confirmed (approved 2026-12-07).
- **F25.3 Augmentation, robustness:** no model passes the success rule. Char TF-IDF is significantly
  more robust on 2 fair types (random 50%: -0.019 [-0.033, -0.007]; lexicon 50%: -0.014 [-0.028,
  -0.000]; both thresholds) but loses 0.011-0.012 clean macro-F1 (limit 0.005). BiLSTM: only the
  targeted attested part at 0.5 (100%: -0.008 [-0.015, -0.001]), nothing matched. XLM-R and word
  TF-IDF: no fair type. No model is significantly less robust on a fair type. *Source:*
  `tbolid_aug_vs_original.csv`, `tbolid_aug_success.csv`. *Status:* confirmed (approved 2026-12-07).
- **F25.4 M1 phonetic key (K2):** clean: word TF-IDF -0.006 [-0.024, +0.010], BiLSTM -0.022
  [-0.037, -0.006] (matched -0.015). Robustness only on key-word noise: word TF-IDF targeted 100%
  -0.035 [-0.050, -0.019] (matched -0.046), BiLSTM matched -0.016 [-0.026, -0.006]; 1 fair type
  each, so neither passes (on BanTH the keyed BiLSTM passed narrowly, F16.13). *Source:*
  `tbolid_m1_clean.csv`, `tbolid_m1_vs_original.csv`, `tbolid_m1_success.csv`. *Status:* confirmed (approved 2026-12-07).

### Section 26: Robustness methods on TB-OLID, Part 2: M10 and M0 (notebook 06; Stage 5)
- **F26.1 M10 failed (collapse):** the first seed (42) of M10 with the long setup collapsed (min
  train CE 0.697, 94.2% of val predicted offensive, stopped at epoch 2); as pre-registered, M10
  stopped and was not evaluated. *Source:* `tbolid_m10_collapse_check.csv`,
  `tbolid_m10_history_l1_seed42.csv`, `tbolid_m10_success.csv`. *Status:* confirmed (approved 2026-12-07).
- **F26.2 M0 ensembles:** chosen weights (part A) 0.7 char + XLM-R, 0.7 char + BiLSTM, 0.3 BiLSTM +
  XLM-R, 0.4 all four (long XLM-R, seeds 43 and 44 paired by seed). No ensemble passes: char +
  XLM-R with equal weights is significant on 2 fair types (multi-change, calib2) but loses 0.025
  clean; BiLSTM + XLM-R (chosen weight) only on targeted (clean +0.002). Every ensemble with char
  TF-IDF is below char TF-IDF alone on clean test (-0.006 to -0.025). *Source:* `tbolid_m0_weights_val.csv`,
  `tbolid_m0_clean.csv`, `tbolid_m0_vs_best_member.csv`, `tbolid_m0_success.csv`. *Status:* confirmed (approved 2026-12-07).

### Section 27: BanTH robustness methods on TB-OLID (notebook 06; Stage 5a, no training)
- **F27.1 Transfer of the BanTH methods:** the saved BanTH augmented and M10 models vs their BanTH
  originals on the TB-OLID suite: no significant gain on random noise (the only fair type here;
  lexicon and the targeted attested part are BanTH spellings both models saw), so this test can
  only be descriptive. Augmented BanTH XLM-R is more robust on key-word noise at 0.5 (targeted
  100%: -0.018 [-0.030, -0.006]; attested part -0.009). *Source:* `tbolid_transfer_vs_original.csv`,
  `tbolid_transfer_success.csv`. *Status:* confirmed (approved 2026-12-07).
- **F27.2 Clean TB-OLID:** with thresholds matched on TB-OLID val, BanTH M10 is better than BanTH
  XLM-R (+0.029 [0.014, 0.044]); augmented XLM-R +0.014 [-0.000, +0.028]; other methods -0.015 to
  +0.006. *Source:* `tbolid_transfer_clean.csv`, `tbolid_transfer_thresholds.csv`.
  *Status:* confirmed (approved 2026-12-07).
- **F27.3 Stage 5 overview:** 35 verdict rows, none passes (`tbolid_stage5_success.csv`); all
  method rows in `tbolid_method_comparison.csv`. *Status:* confirmed (approved 2026-12-07).

### Section 28: Two more transformers, tlit and HateBERT (notebook 06; step 11a, measurement)
tlit = aplycaebous/tb-XLM-R-fpt (Fahim et al., "BanglaTLit: A Benchmark Dataset for
Back-Transliteration of Romanized Bangla", Findings of EMNLP 2024): xlm-roberta-base further
pre-trained on BanglaTLit-PT (245,727 Romanized Bangla texts). HateBERT = GroNLP/hateBERT (Caselli
et al., WOAH 2021). Both fine-tuned exactly as our XLM-R (schedule B), 3 seeds, on BanTH and TB-OLID.
- **F28.1 Training:** 12 runs, none collapsed, none crashed (all first attempts); 2-4 epochs, best
  epoch 1-4; lowest train loss 0.267-0.436. Peak GPU memory of one training step (batch 16, length
  128, fp16): tlit 5.24 GB, HateBERT 2.10 GB of 6 GB. *Source:* `step11_collapse_check.csv`,
  `step11_memory_probe.csv`, `tlit_history_seed*.csv`, `hatebert_history_seed*.csv`,
  `tbolid_tlit_history_seed*.csv`, `tbolid_hatebert_history_seed*.csv`. *Status:* confirmed (approved 2026-12-08).
- **F28.2 Tokenizers:** tlit's tokenizer is identical to XLM-R's (same vocabulary). On clean BanTH,
  XLM-R/tlit use 1.88 tokens per word and HateBERT 2.11 (random 50%: 2.02 vs 2.21); HateBERT has
  0.94% unknown tokens on BanTH (XLM-R 0.08%; both 0 on TB-OLID); at most 0.72% of comments are cut
  at 128 tokens (TB-OLID 0.10%). *Source:* `step11_subword_diagnosis.csv`. *Status:* confirmed (approved 2026-12-08).
- **F28.3 Clean BanTH:** tlit 0.770 ± 0.007 [0.757, 0.784], HateBERT 0.766 ± 0.006 [0.752, 0.780]
  (XLM-R 0.770, char TF-IDF 0.770). Paired: tlit - XLM-R -0.000 [-0.009, +0.008], tlit - char
  +0.000 [-0.011, +0.011], HateBERT - XLM-R -0.004 [-0.013, +0.005], HateBERT - char -0.004
  [-0.014, +0.006]; threshold matched to XLM-R's val share: tlit 0.772, HateBERT 0.770, all CIs
  include 0. ROC-AUC: char 0.870, tlit 0.864, XLM-R 0.856, HateBERT 0.853. *Source:*
  `step11_clean_scores.csv`, `step11_clean_pairwise.csv`, `step11_thresholds.csv`. *Status:* confirmed (approved 2026-12-08).
- **F28.4 Clean TB-OLID:** tlit 0.732 ± 0.019 [0.706, 0.756], above the 4-epoch XLM-R (+0.042
  [0.021, 0.063]; matched +0.031 [0.011, 0.049]), the long XLM-R (+0.060 [0.037, 0.081]) and
  HateBERT (+0.053 [0.026, 0.079]); level with char TF-IDF (+0.010 [-0.017, +0.036]); ROC-AUC 0.823
  (char 0.815, XLM-R 0.764). HateBERT 0.679 ± 0.006, below char TF-IDF (-0.044 [-0.068, -0.019]),
  level with XLM-R (-0.011 [-0.033, +0.011]). The direction matches the BanglaTLit paper (TB-OLID:
  tb-XLM-R above XLM-R), whose split and metric differ from ours (C32). *Source:*
  `step11_clean_scores.csv`, `step11_clean_pairwise.csv`. *Status:* confirmed (approved 2026-12-08).
- **F28.5 BanTH robustness:** tlit vs XLM-R: no significant drop gap in any of the 14 noise settings
  at threshold 0.5 or matched (closest: attested 25% -0.003 [-0.007, -0.000], upper bound rounds to
  0). HateBERT drops more than XLM-R under multi-change 50% (+0.009 [0.001, 0.017]) and calib2 50%
  (+0.009 [0.001, 0.018]); matched also calib2 25% (+0.006). Char TF-IDF is more robust than tlit on
  random 50% (+0.017 [0.007, 0.026]), calib2 25%/50% (+0.010), targeted 50% (+0.007) and 100%
  (+0.013 [0.004, 0.021]), and more robust than HateBERT in 8 settings; neither new model is
  significantly more robust than char TF-IDF anywhere. Hate recall drop, random 50%: char 0.076,
  XLM-R 0.107, tlit 0.110, HateBERT 0.123; targeted 100%: 0.093, 0.119, 0.124, 0.113. Key words vs
  control (100%): tlit +0.033 [0.024, 0.041], HateBERT +0.029 [0.022, 0.037]. *Source:*
  `step11_banth_vs_reference.csv`, `step11_banth_summary.csv`, `step11_banth_targeted_vs_control.csv`.
  *Status:* confirmed (approved 2026-12-08).
- **F28.6 TB-OLID robustness:** tlit is more robust than the 4-epoch XLM-R on random 25% (-0.017
  [-0.030, -0.004]) and calib2 25% (-0.017 [-0.029, -0.004]) (also matched), not at 50% and not
  against the long XLM-R. Against char TF-IDF, tlit is more robust with 68 key words (100%: -0.019
  [-0.036, -0.003]) and 300 key words (100%: -0.027 [-0.049, -0.005]; matched also 50%), but not with
  the main 100 key words (-0.014 [-0.032, +0.004]). HateBERT drops more than XLM-R with 68 key words
  at 100% (+0.015 [0.002, 0.029]) and less than XLM-R on rules 25% (weaker test). Offensive recall drop with
  100 key words at 100%: tlit 0.070, XLM-R 0.080, char 0.097, HateBERT 0.105; key words vs control
  stays significant for every model (tlit +0.029 [0.017, 0.042]). *Source:*
  `step11_tbolid_vs_reference.csv`, `step11_tbolid_summary.csv`, `step11_tbolid_targeted_vs_control.csv`.
  *Status:* confirmed (approved 2026-12-08).
- **F28.7 Seen vs unseen spellings (BanTH, rules and random 25/50%):** extra flips on comments with an
  unseen new spelling (vs all seen in train) do not differ from XLM-R: tlit - XLM-R -0.24 to +0.01
  points, HateBERT - XLM-R +0.32 to +0.70, every CI includes 0. Secondary split by BanglaTLit-PT
  (49.5% of rules and 66.7% of random new spellings are not in the corpus vs 56.7% and 75.4% not in
  BanTH train): tlit - XLM-R -0.49 to +0.41 points, all CIs include 0, so spellings seen in
  pre-training do not make tlit more stable. *Source:* `step11_seen_unseen.csv`. *Status:* confirmed (approved 2026-12-08).
- **F28.8 Overlap sensitivity:** 57 BanTH test comments (25 hate) match a BanglaTLit-PT text. Without
  them, tlit - XLM-R clean -0.000 [-0.009, +0.008] and no tlit vs XLM-R robustness result changes; vs
  char TF-IDF, 4 settings become significant in the same direction (char more robust: calib 25% and
  50%; matched calib 50% and calib2 50%). *Source:* `step11_overlap_sensitivity.csv`,
  `tlit_pretraining_overlap.csv`. *Status:* confirmed (approved 2026-12-08).

### Section 29: Robustness methods for tlit on BanTH (notebook 06; step 11b, revised plan)
Plan revised by the user from the 11a results, before any method results (PLAN.md): M10 and M0 for
tlit only; augmentation for tlit and all HateBERT methods (11c) dropped.
- **F29.1 M10 training:** tlit_pcons_l1_seed{42,43,44} (Section 19 views: 24,453 K2 key views and
  22,778 Section 9 copies; lambda 1.0), no collapse (min train CE 0.293-0.374), 69-88 min per run.
  Seeds 43 and 44 each ran out of GPU memory once in epoch 1 and finished on the automatic re-run
  (crash rule). Seed 42 clean val 0.792 vs tlit 0.770, so seeds 43/44 were trained. *Source:*
  `tlit_m10_val.csv`, `tlit_m10_history_l1_seed*.csv`. *Status:* confirmed (approved 2026-12-09).
- **F29.2 M10 clean:** 0.783 ± 0.002 vs tlit 0.770 (+0.012 [0.006, 0.020]; threshold matched +0.0132
  [0.0065, 0.0205]); hate precision 0.689 vs 0.671, hate recall 0.689 vs 0.676. Level with the XLM-R M10
  (0.786; -0.003 [-0.012, +0.005]). *Source:* `tlit_m10_clean.csv`, `tlit_m10_summary.csv`. *Status:* confirmed (approved 2026-12-09).
- **F29.3 M10 robustness and success rule:** vs tlit, significant only on weaker tests: multi-change
  50% -0.010 [-0.017, -0.004], calib2 50% -0.009 [-0.015, -0.003], calib 50% -0.008 [-0.015, -0.002],
  targeted 50% -0.005 and 100% -0.013 [-0.019, -0.007] (matched: multi-change, calib2, targeted). Not
  on the fair types: random 50% -0.006 [-0.012, +0.001], attested, targeted attested part 100% -0.005
  [-0.010, +0.000]. Success rule: fails (0 of 3 fair types, at 0.5 and matched). Hate recall drop,
  tlit -> M10: random 50% 0.110 -> 0.073, multi-change 50% 0.107 -> 0.064, calib2 50% 0.101 -> 0.059,
  targeted 100% 0.124 -> 0.079. Vs the XLM-R M10: no significant drop gap at 0.5; matched, tlit M10 is
  less robust on the targeted attested part 100% (+0.004 [0.000, 0.009]). *Source:*
  `tlit_m10_vs_reference.csv`, `tlit_m10_success.csv`, `tlit_m10_summary.csv`. *Status:* confirmed (approved 2026-12-09).
- **F29.4 M10 seen vs unseen:** extra flips on comments with an unseen new spelling do not shrink:
  M10 - tlit -0.33 [-1.44, +0.80] (random 25%) to +0.30 points (random 50%), every CI includes 0.
  *Source:* `tlit_m10_extra_flips.csv`. *Status:* confirmed (approved 2026-12-09).
- **F29.5 M0 char TF-IDF + tlit:** weight of char TF-IDF chosen on val 0.6. Clean 0.780 ± 0.004, above
  tlit, its best clean member (+0.010 [0.004, 0.016]; equal weights +0.0085; matched +0.0105). Against
  the best member per setting it is more robust on no fair type and less robust than char TF-IDF on
  random 50% (+0.010 [0.002, 0.018]; equal weights also targeted 100% +0.0075 [0.0005, 0.0148]). Success rule: fails
  (all 3 versions). *Source:* `tlit_m0_clean.csv`, `tlit_m0_vs_best_member.csv`, `tlit_m0_success.csv`,
  `tlit_m0_weights_val.csv`. *Status:* confirmed (approved 2026-12-09).
- **F29.6 Reading:** as for XLM-R (F19.3-F19.6), M10 makes tlit more accurate and more stable under
  realistic multi-change, calibrated and key-word noise, but not on the fair types, and it does not
  help with unseen spellings. Rows in `method_comparison.csv` ("M10_phonetic_consistency_tlit",
  "M0_ensemble_tlit"). *Status:* confirmed (approved 2026-12-09).

### Section 30: Post-hoc, hate recall drop under M10 (notebook 06; secondary analysis)
POST-HOC: requested by the user on 2026-12-09, after the step 11b results; it does not change any
success-rule verdict (F19.6, F29.3 stand). Why recall: the headline (target message) is about missed
hate (key-word re-spelling cuts hate recall), so we also check whether M10 reduces the loss of hate
recall, not only the macro-F1 drop. Design: paired bootstrap (1,000 resamples of the test comments,
seed 42) of hate recall drop (clean minus noisy) of M10 minus that of the clean model of the same
seed, mean over 3 model seeds and 3 perturbation seeds; fair types only (random, attested, attested
part of key-word noise); threshold 0.5 and threshold matched (negative = M10 loses less hate recall).
- **F30.1 tlit M10: less hate recall lost on all 3 fair types.** Random 25% -0.021 [-0.030, -0.012],
  50% -0.037 [-0.048, -0.025] (recall drop 0.110 -> 0.073); attested 50% -0.017 [-0.026, -0.008]
  (0.023 -> 0.006); targeted attested part 50% -0.012 [-0.018, -0.006], 100% -0.023 [-0.032,
  -0.013] (0.048 -> 0.025). Threshold matched also 3 of 3 (random 50% -0.033 [-0.044, -0.020]).
  Every per-seed gap is negative. *Source:* `m10_recall_drop_posthoc.csv`. *Status:* confirmed as post-hoc (approved 2026-12-09).
- **F30.2 XLM-R M10: less hate recall lost on 2 of 3 fair types.** Attested 50% -0.012 [-0.020,
  -0.005] (0.023 -> 0.010); targeted attested part 50% -0.014 [-0.019, -0.008], 100% -0.022 [-0.031,
  -0.013] (0.046 -> 0.024). Not random (50%: -0.004 [-0.016, +0.006]; the seeds disagree: +0.008,
  +0.024, -0.046). Threshold matched also 2 of 3. No fair type is significantly worse for either
  model. *Source:* `m10_recall_drop_posthoc.csv`. *Status:* confirmed as post-hoc (approved 2026-12-09).
- **F30.3 Reading:** by the pre-registered macro-F1 drop, M10 is more robust on 1 of 3 fair types
  (XLM-R) and 0 of 3 (tlit); by hate recall drop on 2 and 3. The robustness M10 adds is mostly
  fewer missed hate comments under re-spelling, which is the error the headline is about, and it
  survives threshold matching (so it is not only from predicting more hate). Post-hoc and chosen
  after seeing the 11b recall numbers (C40): supporting evidence only, not a method success.
  *Status:* confirmed as post-hoc (approved 2026-12-09).

### Section 31: Zero-shot LLM check, local models (notebook 06; step 12, pre-registered)
Pre-registered in PLAN.md on 2026-12-09 before any LLM run. Local only: no API; no comment text
left the PC. 4-bit models; P(hate) read from the yes/no next-token probabilities (no free text).
Same 500 test comments for every model (stratified by label and by key-word change; 130 change
under key-word noise); clean, random 50%, calib2 50%, key-word (targeted) 100% and its matched
control, 3 perturbation seeds. XLM-R, char TF-IDF and tlit from earlier caches on the same comments.
- **F31.1 Setup:** Qwen3-4B-Instruct-2507 and Gemma 4 E4B-it (both Apache 2.0). Prompt chosen on 300
  val comments only, then fixed: P3 (definition + spelling note) for both (val macro-F1 Qwen
  0.554 / 0.588 / 0.598, Gemma 0.565 / 0.581 / 0.610 for P1 / P2 / P3). Probability on the yes/no
  tokens 1.000 (Qwen) and 0.996 (Gemma) on test. Matched threshold (val share of XLM-R, 28.6%):
  Qwen 0.699, Gemma 0.0051 (Gemma predicts hate for only 8.3% of val at 0.5). *Source:*
  `step12_prompt_choice.csv`, `step12_thresholds.csv`, `step12_run_log.csv`,
  `step12_test_subset_ids.csv`. *Status:* confirmed (approved 2026-12-09).
- **F31.2 Clean: far below the trained models.** Macro-F1 Qwen 0.583 (matched 0.584), Gemma 0.568
  (matched 0.647) vs XLM-R 0.778, char TF-IDF 0.782, tlit 0.782 on the same comments; Qwen - XLM-R
  -0.196 [-0.250, -0.141], Gemma - XLM-R -0.210 [-0.273, -0.154] (matched -0.132 [-0.188, -0.077]).
  Qwen over-predicts hate (recall 0.507, precision 0.387); Gemma at 0.5 under-predicts (recall
  0.197, precision 0.609). *Source:* `step12_clean.csv`, `step12_summary.csv`. *Status:* confirmed (approved 2026-12-09).
- **F31.3 Smaller drops, from a low level.** Macro-F1 drop at random 50% / calib2 50% / key-word
  100%: Qwen 0.004 / 0.018 / 0.001, Gemma 0.036 / 0.012 / 0.018 vs XLM-R 0.062 / 0.050 / 0.047 and
  char TF-IDF 0.023 / 0.037 / 0.029. Vs XLM-R significant for Qwen on random (-0.059 [-0.096,
  -0.023]) and key words (-0.046 [-0.080, -0.012]), matched on all 3; for Gemma on calib2 (-0.039
  [-0.074, -0.003]) and key words (-0.029 [-0.059, -0.000]). Vs char TF-IDF only Qwen on key words
  (-0.028 [-0.057, -0.002]). Hate recall drop: Qwen 0.026 / 0.023 / 0.005, Gemma 0.049 / 0.019 /
  0.026 vs XLM-R 0.132 / 0.105 / 0.138 and char 0.070 / 0.084 / 0.101 (smaller than XLM-R for both
  LLMs on all 3, e.g. Qwen key words -0.134 [-0.207, -0.061]). *Source:* `step12_vs_reference.csv`,
  `step12_recall_vs_reference.csv`, `step12_summary.csv`. *Status:* confirmed (approved 2026-12-09).
- **F31.4 But the LLM predictions are less stable.** Flip rate at random 50%: Qwen 19.1% (10.4% to
  non-hate, 8.7% to hate), Gemma 6.6% at 0.5 and 17.3% matched, vs XLM-R 11.2% and char 10.0%;
  calib2 50%: Qwen 18.0% vs XLM-R 11.7%. Flips go both ways, so totals (macro-F1, recall) change
  little while single predictions change often. Descriptive (no bootstrap). *Source:*
  `step12_summary.csv`. *Status:* confirmed (approved 2026-12-09).
- **F31.5 Key words barely matter for the LLMs.** Key-word minus matched-control drop at 100%: Qwen
  -0.011 [-0.032, +0.009], Gemma +0.017 [+0.000, +0.034] vs XLM-R +0.042 [+0.018, +0.065], tlit
  +0.045 [+0.020, +0.071], char TF-IDF +0.021 [+0.001, +0.043]. Hate recall drop, key words vs
  control: Qwen 0.005 vs 0.028, Gemma 0.026 vs 0.002, XLM-R 0.139 vs 0.001. *Source:*
  `step12_targeted_vs_control.csv`. *Status:* confirmed (approved 2026-12-09).
- **F31.6 Reading:** small local zero-shot LLMs are not a better option here: they are about 0.13-0.21
  macro-F1 below the trained models. Their smaller drops come with a low starting level and less
  stable predictions, so they are not evidence of real robustness (C41). The key-word vulnerability
  belongs to classifiers trained on BanTH, which learn the key words; zero-shot models do not rely
  on them. The target message is unchanged; it is about trained classifiers. *Status:* confirmed (approved 2026-12-09).

---

## 3. Superseded findings

| Old claim (first stated) | New evidence | Why it changed | Date |
|---|---|---|---|
| "XLM-R drops significantly more than the BiLSTM at 50%" (Section 8, 2026-11-30): rules +0.009 [0.001, 0.017], random +0.010 [0.002, 0.018] | Multi-change 50%: +0.002 [-0.006, +0.010]; targeted 100%: -0.002 [-0.011, +0.006] (`multi_model_bootstrap.csv`, `targeted_model_bootstrap.csv`) | Holds only under single-change noise, which is gentler than real spelling variation (F10.1); with realistic or key-word noise the gap disappears | 2026-12-01 |
| "Letter-level models (char TF-IDF, BiLSTM) are the most robust" (Section 8 hypothesis, 2026-11-30): e.g. char vs XLM-R random 50% -0.016 [-0.025, -0.007] | Multi-change 50%: char, BiLSTM and XLM-R tie (F11.4); targeted: char TF-IDF best, BiLSTM = XLM-R (F12.3) | The ranking depends on noise realism: the advantage was measured under gentle single-change noise | 2026-12-01 |
| BiLSTM test macro-F1 0.739 (first setting, one run, 2026-11-27; `bilstm_scores.csv`: 0.7386) | 0.7543 ± 0.0051 after val tuning and 3 seeds (`bilstm_seed_summary.csv`) | Mean+max pooling chosen on val; 3 seeds give a fairer estimate | 2026-11-30 |
| XLM-R test macro-F1 0.773 (one 7-epoch run; `xlmr_scores.csv`: 0.7733) | 0.7702 ± 0.0036 over 3 seeds (`xlmr_seed_summary.csv`) | Single run refined by seed averaging (seed 42 reproduces 0.773) | 2026-11-30 |
| "Augmentation improves the BiLSTM's hate recall drop" (Section 9 checkpoint A, 2026-12-01) | With val-matched thresholds none of the BiLSTM's gains is significant (`aug_bootstrap_gain.csv`, F9.4) | Part of the gain came from predicting more hate (lower precision), not robustness | 2026-12-01 |
| Previous draft target message (2026-12-01): "Romanized Bangla classifiers look robust to average spelling variation, but they fail on unseen spellings and on misspelled key words. The most accurate model is not the most robust, and augmentation gives much less than it seems under fair evaluation." | Key-word noise is the strongest effect (F12.2, F12.5-F12.6); the ranking depends on noise realism, with only char TF-IDF consistently strong (F11.4, F12.3, F12.6); on key-word noise augmentation helps word TF-IDF and XLM-R even at matched thresholds (F12.8) | "Gives much less than it seems" is too strong after targeted noise; "unseen spellings" is weaker than the key-word effect; replaced by the current draft (header) | 2026-12-01 |
| Second draft target message (2026-12-01): "...Which model looks most robust depends on how realistic the noise is: only character n-grams stay consistently strong. Standard defenses help only partly." | Char TF-IDF is never significantly worse than any model (headline 4), but it is not significantly better than XLM-R under multi-change noise (F11.4, F12.6); augmentation and normalization behave differently (F12.8 vs F9.5) | Wording made more precise: "never significantly worse than a large transformer" instead of "consistently strong", and the two defenses stated separately | 2026-12-01 |
| "Char TF-IDF is significantly the most robust to key-word noise" (Section 12, 2026-12-01): significant vs XLM-R, BiLSTM and word TF-IDF at 50% and 100% | With equal word counts, char vs BiLSTM at 50%: -0.004 [-0.009, +0.0003]; all other char comparisons stay significant (`sensitivity_equal_counts_pairs.csv`, F12.3) | One of the sensitivity checks removes significance for one comparison; status changed to "weakened" | 2026-12-01 |
| "Augmentation significantly helps the BiLSTM on key-word noise" (Section 12, 2026-12-01): +0.010 [0.006, 0.015] at 100% | With val-matched thresholds: +0.004 [-0.001, +0.009] (`targeted_aug_bootstrap_matched.csv`, F12.8) | As in Section 9, part of the BiLSTM's gain comes from predicting more hate; word TF-IDF and XLM-R gains survive matching | 2026-12-01 |
| "Only the keyed BiLSTM passes the M1 success rule" (headline 8, 2026-12-01) | Word TF-IDF at K2.5 also passes on test (calib2, targeted, multi-change; `m1_k25_success.csv`, F16.8) | K2.5 (the one allowed fix) was added after that claim; it was not the val-chosen level, so the claim now reads "of the chosen level" | 2026-12-02 |
| "XLM-R on K2 text loses accuracy (-0.0245)" (headline 8 and F16.9, seed 42 only, 2026-12-02) | Seeds 42 and 44: -0.0092 [-0.0177, -0.0006] at threshold 0.5, -0.0045 [-0.0129, +0.0044] threshold matched; seed 44 keyed is above its original (0.772 vs 0.766) (`m1_xlmr_clean.csv`, F16.12) | One seed overstated the loss; seed 43 collapsed and is excluded by the collapse rule (F16.11) | 2026-12-02 |
| "The key's robustness gain appears for XLM-R only at threshold 0.5" (F16.10, seed 42, 2026-12-02) | Seeds 42 and 44 with threshold matching: targeted 100% -0.009 [-0.015, -0.002] (`m1_xlmr_vs_original.csv`, F16.12) | With two seeds the targeted gain survives threshold matching; F16.10 replaced by F16.13 | 2026-12-02 |
| Rule order in `extract_rules()` and Section 7 realism counts (2026-11-30) | Tie-break fix: same 391 rules; realism per-type counts changed by up to 10, totals and percentages identical (42.9%) | Ties in rule counts were ordered by Python's set order; the saved noisy sets stay official | 2026-11-30 |
| "The all-four ensemble is our most accurate classifier" (headline 7, 2026-12-01) | The single M10 XLM-R reaches the same clean macro-F1: 0.7860 vs 0.7857 (`method_comparison.csv` clean rows, F19.3) | A single model now ties the ensemble (no paired test between them); wording changed to "together with the single M10 XLM-R" | 2026-12-07 |
| "A BanTH-trained model is expected to miss individual and untargeted offence" on TB-OLID (C28, 2026-12-07) | At threshold 0.5, BanTH models' recall: group 0.39-0.49, individual 0.45-0.51, untargeted 0.37-0.50 (`tbolid_recall_by_target.csv`, F23.2) | The models miss offence of all target types about equally; the gap is mostly the decision threshold (F23.1) | 2026-12-07 |
| "TB-OLID XLM-R is probably under-trained; its weak clean score partly reflects the 4-epoch cap" (C30, F21.1, 2026-12-07) | Long schedule (at most 10 epochs): no run hits the cap; clean test 0.672 vs 0.690 (-0.018 [-0.035, -0.002]); robustness unchanged (`tbolid_xlmr_long_audit.csv`, `tbolid_long_pairwise.csv`, F24.2-F24.4) | Longer training was tested (pre-registered) and does not raise the clean score: the under-training explanation was wrong, and XLM-R is weaker on TB-OLID for another reason | 2026-12-07 |
| "Part of the M5 alpha 0.1 clean loss may come from the 4-epoch cap" (C21, 2026-12-06) | Val macro-F1 fell at epoch 4 (0.7361 -> 0.7348), so patience 1 ends the run there (`m5_sr2_history_a0.1_seed42.csv`) | Only the train loss was still falling; with a 7-epoch cap the run would stop at the same epoch, so the cap did not limit it | 2026-12-06 |

---

## 4. Caveats and limitations found so far

- **C1 Attested spellings come from train:** every attested spelling occurs in BanTH train (0% unseen,
  `bias_unseen_share.csv`), so the models have seen them; their small drops partly reflect this.
- **C2 Rules noise is not a fair test for augmentation**, which used the same generator; multi-change
  noise and the multi-change half of targeted noise use the same rules (weaker tests).
- **C3 Attested noise is not a fair test for lookup normalization** (the mapping uses the same pairs).
- **C4 About 10% of multi-change outputs look odd** (10.41%: new q/x, doubled first letter or an
  unseen letter triple; `multi_odd_forms.csv`); they come from the Dakshina rules (single rules 6.26%).
  Leaving them out (F12.6) keeps every main conclusion, but word TF-IDF's lower robustness under
  multi-change noise is then significant only against the BiLSTM.
- **C5 Only 31.3% of multi-change spellings already occur in BanTH train** (`multi_realism.csv`).
- **C6 BanTH's Bangla column is machine-made:** alignment errors exist (e.g. unrelated words such
  as "hotta" or "bondo" listed among spellings of "good" in `spelling_variants_auto.csv`), so the
  BanTH same-word edit-distance reference may slightly overstate real variation.
- **C7 Single annotator so far:** no labels or noisy versions have been checked by humans yet
  (label check 0 / 100 filled; realism tests not returned).
- **C8 Many comparisons:** 36+ paired tests per analysis; we trust only patterns that repeat across
  noise types.
- **C9 Key-word confounds:** key words are chosen because models rely on them, and comments with a
  changed key word are mostly hate (600 of 912 vs 1,833 of 7,732; `keyword_flips.csv`); the matched
  control (Section 12) addresses the first point.
- **C10 Saved noisy sets predate the rule tie-break fix:** rebuilding the rules sets would change
  3-27 words per set (attested and random sets reproduce exactly).
- **C11 Dakshina vs BanTH:** Dakshina's romanizations come largely from Indian Bengali sources
  and a more careful writing style; BanTH is Bangladeshi social-media text. Differences may
  reflect region, style or both. Step 7 compares them.
- **C12 Threshold matching is done for random, attested and targeted noise, not yet for
  multi-change noise**; augmented models reuse the original hyperparameters (not re-tuned).
- **C15 Calibrated noise is calibrated and checked on the same train data:** its rule weights come
  from BanTH train habits and its realism (36.4%) is measured on BanTH train words, so that number
  is optimistic; the odd-form filter does not catch every implausible form (e.g. khub -> kohub,
  khhub in the 05 §14.1 examples). It is used for testing only, never for training. calib2 (F14.5)
  removes digraph-splitting forms automatically, but its rule filter is not yet human-reviewed and
  some unusual forms remain (e.g. khub -> kcub, khubr in the 05 §14.3 examples).
- **C14 Sensitivity checks treat failing comments as unchanged** (clean predictions), which lowers
  the amount of noise and the power of the tests (e.g. 28% of multi-change comment-runs contain an
  odd form); they show the direction of each result, not exact effect sizes.
- **C13 XLM-R fp16 predictions differ for a few borderline comments** depending on batch grouping
  (99.96-100% agreement); within each analysis every text is predicted once (cached).
- **C16 M0 comparisons:** the "best member" is picked per noise setting as the member with the
  smallest drop on test; this makes the comparison stricter for the ensemble, never easier. Char
  TF-IDF and XLM-R tie on clean test (0.7702 vs 0.7703), so the clean rule is checked against
  XLM-R. M0 uses labels from saved probabilities (P > 0.5), which match the saved 0/1 predictions
  for 99.998% of rows (fp16, C13); member drops differ from F14.3 by at most 0.0001.
- **C17 Phonetic key vs our noise generators:** the key was written from Bangla phonetics, not from
  the noise rules, but both describe the same language: K2 undoes aspiration changes and K3 removes
  every vowel, so K3 can cancel vowel-only re-spellings, which are common in multi-change and calib2
  noise (rules-based) but not in random letter edits. This is why K3's large gains appear on
  rules-based noise and not on random noise. The level was chosen on val noise built with the same
  generator types (random, attested, multi-change; new val sets, seed 42).
- **C18 The keyed BiLSTM's pass is narrow:** with threshold matching, its attested gain is
  significant only at 25% (-0.004 [-0.007, -0.001]; 50%: -0.005 [-0.009, +0.000]) and it is one of
  many tests (C8); at threshold 0.5 only targeted passes, and on the control sets the keyed BiLSTM
  is slightly less robust (+0.003 [0.001, 0.005] at 100%). The repeated pattern is the targeted gain
  (word K1, K2, K3 and BiLSTM K2).
- **C19 The word TF-IDF K2.5 pass is a test-set observation:** the level was chosen once on val for
  all models (mean of word and char TF-IDF) before test results were seen, and K2.5 lost on val
  because of char TF-IDF. Choosing a level per model would be a new rule; using the test result to
  switch to K2.5 would be tuning on test. Its gains are on rules-based multi-change and calib2 noise
  (vowel changes, C17) and targeted noise, not on random or attested noise.
- **C20 Keyed XLM-R rests on two seeds:** seed 43 collapsed and, by the collapse rule, was not
  replaced (F16.11). The two per-seed clean differences disagree in sign (-0.024, +0.006), so the
  mean (-0.009) is uncertain; its reference is the original XLM-R on the same two seeds (0.770, as
  for 3 seeds). All three keyed runs were trained in a separate Python process with the notebook's
  code and settings, because the notebook kernel ran out of GPU memory; for seed 42 a first attempt
  crashed while saving after epoch 1 (no model kept), and the retry reproduced epoch 1 exactly
  (val 0.6828).
- **C21 M5 training conditions:** the sr2 runs were trained in a separate Python process with only
  about 2 GB of system RAM free; the low-RAM mode (word cache cleared between epochs, 200 MB shard
  saves) was checked not to change results (same sampled epoch; identical reloaded weights). The
  alpha 0.3 collapse rests on the loss criterion only (lowest 0.683 vs the 0.68 limit); its saved
  model predicts both classes. The alpha 0.1 train loss was still falling at epoch 4 (0.512 vs 0.401
  for the original), but val macro-F1 was not (0.7361 at epoch 3, 0.7348 at epoch 4), so early
  stopping, not the 4-epoch cap, ended the run.
- **C22 M4 vs augmentation is not a pure loss-only comparison:** the consistency loss needs each
  original and its copy in the same batch, so batches hold 36 originals + copies (63.4 rows on
  average) instead of 64 shuffled rows; rows and steps per epoch match closely (830 vs 823). The
  lambda was chosen on val noise that includes multi-change noise (rules-based, a weaker test for
  M4). The targeted attested part leaves 56% of targeted comment-runs unchanged, which lowers its
  power (as in C14).
- **C23 M4 XLM-R and the M10 decision:** the user's message pointed to an earlier message for the
  M4 XLM-R and M10 rules that did not reach the session; the rules were written into PLAN.md from
  the current message, the pre-registered M4 plan and the CLAUDE.md M10 condition, before any XLM-R
  training. The M1 results and the M4 BiLSTM result were already known when the M10 rule was
  written. The original seed 42 clean val is 0.7737 in the M4 val table and 0.7740 in the M5 table
  (one val comment differs; fp16 output depends on batch shape, as in C13); the decision is the same
  with either. The XLM-R M4 gain rests on one fair type (targeted attested part, low power, C22),
  and consistency XLM-R varies more across seeds on clean test (std 0.0068 vs 0.0036). The XLM-R
  pair batches can hold up to 18 rows (16 for augmentation).
- **C24 The augmentation success-rule check is post-hoc:** the Phase 2b success rule and M4's fair
  types were defined after the Section 9 augmentation results were known, and Section 9 itself
  judged augmentation with a different fair-type set; F18.14 is a re-reading of saved models, not a
  pre-registered test, and its passes rest on small gains (at most 0.010) among many comparisons.
- **C25 M10 is not a pure test of the phonetic view:** besides the key view, M10 sees more rows and
  steps per epoch than M4 (77,110 rows and 4,980 steps vs 52,657 and 3,320; 6 originals per batch
  instead of 9), so part of its clean gain may come from more training rows and steps; there is no
  key-only or longer-M4 ablation (stopping rule: planned version only). Lambda 1.0 was fixed with no
  search. M10 was built because M1 XLM-R showed some gain only in the threshold-matched version
  (F18.13). The tie with the all-four ensemble (F19.3) is not paired-tested.
  Update (2026-12-07), partly resolved by the lambda-0 ablation (F19.9-F19.13): with the same
  views, batches and steps, most of the clean and precision gain comes from the views, and the
  consistency term adds key-word robustness and hate recall. Still open: whether the views help
  through their keyed content or through more rows and steps (the ablation has both; no further
  ablation planned). The Section 9 augmented XLM-R (copies only, 16 shuffled rows) has clean
  0.7677 vs 0.7819 for the ablation, a hint that the keyed views or the batch structure matter,
  but not a controlled comparison.
- **C26 Training length (audit from the saved histories, no training; 51 completed runs + 3
  crashes):** BiLSTM (cap 15 epochs, patience 3): no run hit the cap while val was still improving
  (original seed 42, the same run as tuning setting 2, stopped at epoch 15 by early stopping, best
  epoch 12). XLM-R (cap 4 epochs, patience 1): 2 of 21 capped runs hit the cap while val was still
  improving, original seed 43 (val 0.7745 -> 0.7767) and M10 seed 43 (0.7817 -> 0.7841); all others
  stopped by early stopping (3 of them collapsed). Cut-short share per method: original 1 of 3,
  M10 1 of 3, augmentation, M1, M4 and the ablation 0 of 3 (BiLSTM: 0 everywhere), so no method
  hits the cap clearly more often. The original and M10 are cut short in the same seed, so M10 vs
  original is balanced; in comparisons with the original, its seed 43 may be slightly
  underestimated (last-epoch val gain +0.002). Learning rate: the schedule is planned for 7 epochs
  (linear decay after a 10% warmup), so when the capped XLM-R runs stopped it was still 47.6% of
  its peak (epoch 4, 12 runs), 63.5% (epoch 3, 8 runs) or 79.4% (epoch 2, 1 run), and at the best
  epoch mostly 63.5-79.4% (18 of 21 runs); no capped run reached the low-learning-rate end of the schedule.
  The one full 7-epoch run (Section 6, seed 42, decayed to 0) peaked at epoch 3 (0.7740) and never
  beat it in epochs 4-7 (0.7579-0.7695): a hint, from one seed, that longer training would change
  little. *Source:* `training_length_audit.csv`, `xlmr_history.csv`.
- **C27 TB-OLID license (AGPL-3.0):** a copyleft software license on a dataset. Using it for
  research is allowed; anything derived from it that we redistribute (e.g. noisy TB-OLID sets in
  the benchmark release, step 15) may have to carry the same license. Plan: release only ids,
  labels and code for TB-OLID, and ask the faculty before the release.
- **C28 Offensive (TB-OLID) is not hate (BanTH):** TB-OLID's positive class is broader: half of
  its offensive comments target one person, 10% are untargeted profanity, 40% target a group (the
  part closest to hate speech); its positive rate is 42.7-48.9% vs 28.4%. A BanTH-trained model is
  expected to miss individual and untargeted offence, so its clean macro-F1 on TB-OLID mixes label
  shift with domain shift and says little about spelling. For the cross-dataset test we report
  recall by target type, threshold-free scores (ROC-AUC, PR-AUC), threshold matching on TB-OLID
  val, and mainly the drop from clean to noisy for the same model (the label shift is the same in
  both, so the drop still measures spelling robustness).
  Update (Stage 4, 2026-12-07): the expected miss of individual and untargeted offence did not
  appear (F23.2, Section 3); the label difference shows mainly as a lower share of positive
  predictions, which threshold matching on TB-OLID val removes (F23.1).
- **C29 TB-OLID is small and has lost characters:** test has 1,000 comments (BanTH 3,735), so CIs
  will be about twice as wide; 162 comments contain "???" runs (lost emoji or Bangla characters)
  and the text has almost no emoji, unlike BanTH. These are kept as they are (no text repair).
  Measured (Stage 2): clean macro-F1 differences between models have 95% CIs about 0.05 wide
  (e.g. char vs XLM-R +0.032 [0.007, 0.056]), so smaller differences cannot be detected.
- **C30 TB-OLID XLM-R is probably under-trained:** with the fixed setup (schedule B, at most 4
  epochs), all 3 XLM-R runs had their best val epoch at the cap, with val still rising (last-epoch
  gains +0.021, +0.024, +0.003), and the BiLSTM's FastText knows only 3,383 words. The weak
  TB-OLID XLM-R and BiLSTM (F21.2) partly reflect a setup made for 29,879 comments, not the
  architectures; the setup was kept on purpose so that results compare directly with BanTH.
  Update (2026-12-07): tested with a pre-registered long schedule (F24.2-F24.3): the runs stop by
  patience at epoch 3-4 and the clean test score does not rise. The under-training explanation was
  wrong: XLM-R is weaker on TB-OLID for another reason, not yet identified (claim moved to Section 3;
  user note at the Stage 5 approval, 2026-12-07). The small FastText vocabulary remains.
- **C34 Patience 1 with a longer schedule is fragile:** with the schedule planned over 10 epochs,
  the learning rate is still at about its peak at epoch 2, and one val drop there ends the run.
  Seed 42 collapsed this way in all three long-setup XLM-R runs (plain, augmented, M10), while no
  4-epoch TB-OLID run collapsed. Results of the long setup rest on 2 seeds (plain, augmented) or none
  (M10). A minimum number of epochs before early stopping would avoid this, but was not
  pre-registered, so it was not used.
- **C35 Stage 5 on TB-OLID is underpowered:** 1,000 test comments (C29) and, after collapses, 2
  XLM-R seeds; method gains as small as those found on BanTH (F18.14, F19.4) cannot be detected here,
  so "no method passes" means no large gain, not proof of no gain.
- **C31 TB-OLID noise comes from BanTH and Dakshina:** TB-OLID has no Bangla-script column, so
  no noise type is measured on TB-OLID itself: rules, multi-change and calib2 use the Dakshina rules
  and BanTH's letter-change target and letter triples, the lexicon type uses BanTH spellings, and
  the English skip list comes from BanTH. Realism on TB-OLID is assumed from the shared vocabulary
  (F20.5), not tested. For BanTH-trained models, lexicon noise is a weaker test (they saw these
  spellings).
- **C32 The TB-OLID paper's scores are not directly comparable:** the paper reports "F1-score"
  without saying which (its majority-class row, 0.57, equals that baseline's accuracy, 0.573),
  gives no seeds or settings, and its XLM-R (0.41) is below the majority class. Our numbers are
  shown next to theirs (`tbolid_paper_baselines.csv`), not claimed as better or worse.
- **C36 tlit license and use (step 11):** the model card of aplycaebous/tb-XLM-R-fpt states no
  license (the BanglaTLit code and dataset are MIT, base XLM-R is MIT). User decision (2026-12-07):
  research use only; its weights and our fine-tuned tlit_* weights are never shared; our release has
  ids, labels and code only; cite Fahim et al. (Findings of EMNLP 2024) and the model. The user may
  email the authors to confirm the license.
- **C37 tlit pre-training overlap:** 57 BanTH test comments (1.5%; 435 train, 57 val) also appear,
  unlabelled, in BanglaTLit-PT (TB-OLID: 1 train, 0 test). Removing them changes no tlit vs XLM-R
  result (F28.8). Not verified: whether the corpus's 4,170 Aksharantar/Wikipedia texts (Madhani et al.
  2023) include Dakshina material, the source of our noise rules; if so, tlit may have seen some
  Dakshina-style spellings (far fewer than MuRIL, which was excluded for this reason).
- **C38 tlit tokenizer loaded from xlm-roberta-base:** with transformers 5.24 the tb-XLM-R-fpt
  repository's tokenizer files fail to load (no tokenizer class in its config); its sentencepiece
  file is byte-identical to xlm-roberta-base's (same SHA-256), so the xlm-roberta-base tokenizer was
  used. Same vocabulary (F28.2), so the model is unchanged.
- **C39 Step 11 uses XLM-R's settings unchanged:** nothing was re-tuned for tlit or HateBERT
  (pre-registered); some runs stopped at epoch 2 or 3 by patience 1, and tlit's TB-OLID scores vary
  more across seeds (std 0.019). Results describe each model under our fixed setup, not its best
  possible score.
- **C33 Threshold matching uses TB-OLID labels:** the matched threshold for BanTH models is set
  on TB-OLID val labels (500 comments, never test), so those results are not zero-shot; results
  at threshold 0.5 (no TB-OLID information) are always shown next to them.

- **C40 The recall-drop check of M10 is post-hoc (F30.1-F30.3):** it was chosen after the step 11b
  report showed smaller hate recall drops for M10, so it can only support, not establish, a
  robustness gain; the success-rule verdicts (macro-F1 drop) stand. It covers 2 models x 3 fair types
  x 2 rates x 2 threshold versions (24 tests), so a single significant setting means little; we read
  only types that agree across rates, seeds and threshold versions.

- **C41 LLM robustness numbers start from a low level (F31.3-F31.4):** a model near chance has
  less to lose, and flips in both directions cancel in macro-F1 and recall; small LLM drops are not
  evidence of robustness. Only 500 comments (130 changed by key-word noise), so CIs are wide.
- **C42 Step 12 models and setup:** two small 4-bit local models only (not large hosted LLMs); one
  prompt per model chosen on 300 val comments; the LLMs may have seen BanTH (public since
  2024-25) in pre-training (not checkable). Gemma 4 E4B needed about 9 GB of GPU memory at 4-bit
  and ran partly in Windows shared memory (slower, same results); the plan's fallback (E2B "if
  it does not fit 6 GB") was not used because E4B ran (PLAN.md decisions log).
- **C43 LLM scoring change between models:** Gemma's test scores use the last position only
  (logits_to_keep=1, after a GPU out-of-memory crash); this is the same computation (8 val
  comments re-scored: largest difference 0.0001). Qwen was scored before the change.
- **C44 The LLMs are small:** about 4B parameters, run at 4-bit on a 6 GB GPU. The step 12 findings
  (F31.1-F31.6, final summary item 7) apply to small local LLMs only, not to large or hosted LLMs.

---

## 5. Open questions and pending checks

- **Human checks (Phase 1, steps 1 and 3):** label check by helpers (Cohen's kappa, % meaning kept
  for rules vs attested); realism tests for rules and multi-change noise (files in `results/human/`,
  gitignored).
- **Sensitivity checks still open:** key-word list size and minimum count; edit-distance target
  from Dakshina instead of BanTH; threshold matching for multi-change noise; model-vs-model tests
  for augmented models. (Done: equal word counts, odd forms, gain by spelling source, threshold
  matching on targeted noise; F12.5-F12.8.)
- **Step 7 follow-up (open):** whether BanTH-weighted rules (F13.3) would give more realistic noise;
  whether region or writing style drives the differences (needs a careful-style Bangladeshi source).
- **Phase 2b:** all planned methods are done, each scored with `src/method_eval.py` against the reference results of
  F14.3 (test suite and evaluation done; M0 ensemble done and does not work, F15.5; M1 phonetic
  key done, F16.13: helps word TF-IDF and the BiLSTM, not XLM-R; only the keyed BiLSTM passes,
  narrowly; M5 subword regularization done, failed on val, F17.5; M4 consistency training done:
  more accurate, little robustness, fails for both models, F18.11; M10 phonetic-consistency
  training done for XLM-R only, F18.13: most accurate single model, robust only to key-word
  noise, fails, F19.6; its lambda-0 ablation: the clean gain comes mostly from the extra views,
  the consistency term adds key-word robustness, F19.13). No pre-registered method passes for XLM-R (post-hoc augmentation does,
  F18.14).
- **Should the target message mention the phonetic key? (open)** The draft says "lookup
  normalization does not help" (Section 9.2); the phonetic key (a different normalization) helps
  models trained from scratch on key-word noise and passes the success rule only for the BiLSTM,
  narrowly, and it does not help XLM-R (F16.13). The target message is kept unchanged for now.
- **Robustness-accuracy trade-off for XLM-R? (open)** Across methods, XLM-R's robustness gains
  have so far cost clean accuracy, precision or stability (augmentation, keyed XLM-R, M5), while
  the phonetic key improved word TF-IDF and the BiLSTM without a clean loss. Is there a
  robustness-accuracy trade-off for the pretrained model?
  Update (2026-12-07): M4 is the first XLM-R method without a clean loss (+0.005, threshold
  matched +0.006, F18.8), but its robustness gain is narrow (only the attested part of key-word
  noise, F18.9). Post-hoc, plain augmentation is more robust for XLM-R on two fair types with no
  significant clean loss but lower hate precision (F18.14). M10 gives the largest clean gain of
  any XLM-R method (+0.016, higher hate precision, F19.3), but again robustness only on key-word
  noise (F19.4-F19.6): for XLM-R, accuracy gains without a cost are possible, broad robustness
  gains have not been found. The M10 ablation (F19.10) suggests that this clean gain comes mostly
  from training on more (keyed and re-spelled) views, not from the consistency term.
  Update (2026-12-08, step 11b): the same pattern holds for tlit: M10 adds +0.012 clean and
  robustness only on weaker tests (multi-change, calibrated, key words), not on the fair types
  (F29.2-F29.3). Post-hoc (2026-12-09, F30.1-F30.3, C40): measured by hate recall drop instead, M10
  loses less hate under re-spelling on 3 of 3 fair types for tlit and 2 of 3 for XLM-R, also
  threshold matched: its robustness shows in missed hate rather than in macro-F1.
- **Phase 3:** TB-OLID Stages 1-4 done (data F20.1-F20.5, in-domain models F21.1-F21.3, noise
  F22.1-F22.5, cross-dataset test F23.1-F23.6); XLM-R training length tested (F24.1-F24.5) and
  Stage 5 done (F25.1-F27.3: no method passes on TB-OLID; approved 2026-12-07). Step 11a done
  (F28.1-F28.8, approved 2026-12-08): tlit and HateBERT measured on both datasets. Step 11 revised
  from the 11a results (PLAN.md): augmentation for tlit and 11c (HateBERT methods) dropped. Step 11b
  done (F29.1-F29.6, approved 2026-12-09): M10 and M0 for tlit fail the success rule; step 11
  complete. Post-hoc recall check of M10 (F30.1-F30.3, approved 2026-12-09). Step 12 done
  (F31.1-F31.6, approved 2026-12-09): two small local zero-shot LLMs are 0.13-0.21 macro-F1 below
  the trained models, change less in total under noise but flip more, and do not depend on key
  words (C44: small LLMs only). Phase 3 complete (2026-12-09). Step 13 (paper draft) started:
  final summary at the top of this file; paper figures in `results/figures/paper/`. Step 14 (final
  method round: KW-AUG key-word augmentation and ByT5-small) pre-registered 2026-12-09 in PLAN.md;
  Stage 1 only (code, rule split, smoke test, time estimate): no model trained, no results yet.
- **Why does Romanized pre-training help on TB-OLID but not on BanTH? (open)** tlit gains +0.042 over
  XLM-R on TB-OLID (4,000 training comments) and nothing on BanTH (29,879). One reading: further
  pre-training matters when fine-tuning data are small; another: BanglaTLit-PT texts are closer to
  TB-OLID's style. Not tested.
- **Does TB-OLID change the target message? (open)** It supports the key-word part (F22.3, up to
  0.18 offensive recall) and "word TF-IDF least robust"; "a simple character n-gram model is never
  significantly worse than a large transformer" holds on clean TB-OLID (char better) and on all
  noise types except one sensitivity setting (300 key words at 100%, F22.4). New: key-word
  fragility follows the model's own training key words (F23.4). Stage 5 (F25-F27): no method passes
  on TB-OLID, consistent with "lookup normalization does not help" and with augmentation giving only
  model-specific gains; char TF-IDF stays the most accurate TB-OLID model also against the long XLM-R
  (+0.050, F24.3). Step 11a (F28.4, F28.6): tlit is level with char TF-IDF on clean TB-OLID and more
  robust than char TF-IDF in the two key-word sensitivity settings (68 and 300 key words at 100%), so
  on TB-OLID "never significantly worse than a large transformer" fails in the key-word sensitivity
  settings (68 and 300 key words at 100%; 300 also against XLM-R, F22.4), never with the main 100
  key words; on BanTH it still holds against all transformers.
- **Target message:** the current draft (header) is to be confirmed after the human realism tests.

---

## 6. Index of tracked result files (`results/`)

**Data and preprocessing (01 §2-3)**
- `class_balance.csv`: hate / non-hate counts and hate % per split.
- `data_quality.csv`: missing, empty, exact and near duplicates per split.
- `split_overlap.csv`: number of texts shared between splits.
- `text_length_stats.csv`: words per comment (min, max, mean, median, p95, p99) per split.
- `top30_words_per_class.csv`: 30 most frequent words per class (train).
- `spelling_variants_handpicked.csv`: spelling counts of 11 common words (train).
- `spelling_variants_auto.csv`: Bangla words with the most Roman spellings (train).
- `cleaning_report.csv`: texts changed, mentions and URLs removed per split.
- `emoji_hate_rate_train.csv`: most common emojis and their hate rate (train).

**Models (01 §4-6)**
- `tfidf_tuning_val.csv`: val macro-F1 for each C (word and char TF-IDF).
- `baseline_scores.csv`: val/test scores of majority class, word and char TF-IDF.
- `bilstm_history.csv`, `bilstm_scores.csv`: first BiLSTM setting (training curve, val/test scores).
- `bilstm_tuning_val.csv`, `bilstm_tuning_history.csv`: 8 BiLSTM settings on val (seed 42).
- `bilstm_seed_runs_val.csv`, `bilstm_seed_runs_history.csv`: top 3 settings x 3 seeds on val.
- `bilstm_seed_selection_val.csv`: mean ± std val macro-F1 of the top 3 settings.
- `bilstm_history_seed{42,43,44}.csv`: training curves of the final BiLSTM seeds.
- `bilstm_seed_scores.csv`, `bilstm_seed_summary.csv`: final BiLSTM val/test scores per seed, mean ± std.
- `xlmr_history.csv`, `xlmr_scores.csv`: first 7-epoch XLM-R run.
- `xlmr_history_subset.csv`, `xlmr_scores_subset.csv`: 500-comment XLM-R test run (pipeline check only).
- `xlmr_history_seed{42,43,44}.csv`: training curves of the XLM-R seeds.
- `xlmr_seed_scores.csv`, `xlmr_seed_summary.csv`: XLM-R val/test scores per seed, mean ± std.
- `model_comparison_test.csv`: test scores of all models (first runs).
- `model_comparison_seeds.csv`: val/test macro-F1 mean ± std and test 95% CI for all models.
- `model_pairwise_bootstrap.csv`: paired bootstrap of test macro-F1 between models.
- `test_predictions.csv`: test labels and predictions of every model and seed (no text).

**Spelling rules and noise (02 §7)**
- `spelling_rules.csv`: the 391 Dakshina rules (old, new, position, count, chance, prob, type).
- `spelling_rule_types.csv`: rules and pairs per rule type.
- `rule_choice_share.csv`: expected share of picks per rule type for test words.
- `english_skip_check.csv`: English words changed without / with the English filters.
- `attested_variants.csv`: attested spelling pairs from BanTH train (word, variant, Bangla word, count).
- `attested_examples.csv`: 20 random attested pairs for a manual look.
- `perturb_realism_train.csv`: % of new spellings found in BanTH train, per change type.
- `noisy_test_overview.csv`: % of words and comments changed per noise type and rate.
- `noisy_change_types_25.csv`: change types per noise type at 25% (seed 42).

**Bias measurement (02 §8)**
- `bias_runs.csv`: scores, drops and flip rate of every model seed on every set (with/without emojis).
- `bias_summary.csv`: mean ± std of macro-F1, drops, hate recall and flip rate per model and set.
- `bias_matched_25.csv`: the same for the matched 25% sets.
- `bias_drop_bootstrap.csv`: paired bootstrap of drops between models (25% and 50%).
- `bias_rq3_rule_types.csv`: flip rate by rule type (rules 10%) and the random control.
- `bias_emoji_ablation.csv`: clean macro-F1 and drops with and without emojis.
- `bias_topic_check.csv`: flip rates with / without the words hasina, police, meye.
- `bias_unseen_share.csv`: % of new spellings unseen in train per noise type and rate.
- `bias_seen_unseen.csv`: flip rate and hate recall drop, all-seen vs has-unseen comments.

**Augmentation and normalization (03 §9)**
- `aug_bilstm_history_seed{42,43,44}.csv`, `aug_xlmr_history_seed{42,43,44}.csv`: training curves of the augmented models.
- `aug_runs.csv`: scores of every augmented model seed on every set.
- `aug_comparison.csv`: original vs augmented, mean ± std (default threshold).
- `aug_thresholds.csv`: val-matched thresholds of the augmented models.
- `aug_comparison_matched.csv`: original vs augmented at the matched thresholds.
- `aug_bootstrap_gain.csv`: paired bootstrap of gain (drop original - drop augmented), both thresholds.
- `norm_runs.csv`, `norm_comparison.csv`: original models on normalized text, and comparison with un-normalized.
- `norm_bootstrap_gain.csv`: paired bootstrap of the normalization gain.

**Noise diagnosis, multi-change and targeted noise (04 §10-12)**
- `edit_distance_comparison.csv`: letters changed per word, real spelling pairs vs our noise.
- `keywords_train.csv`: the 300 key words with hate log-odds (contains slurs; no comments).
- `keyword_flips.csv`: flip rate and hate recall drop, key word changed vs not.
- `multi_edit_distance_match.csv`: edit-distance match of multi-change noise to the real target.
- `multi_realism.csv`: same-word check and % found in train, single vs multi-change.
- `multi_odd_forms.csv`: share of odd re-spellings per noise type.
- `multi_runs.csv`: scores of original and augmented models on the multi-change sets.
- `multi_vs_single.csv`, `multi_vs_single_bootstrap.csv`: single vs multi-change drops and their paired bootstrap.
- `multi_model_bootstrap.csv`: paired bootstrap between models on multi-change noise.
- `multi_aug_comparison.csv`, `multi_aug_bootstrap.csv`: original vs augmented on multi-change noise.
- `targeted_attested_coverage.csv`: attested coverage of key words vs other words.
- `targeted_runs.csv`: scores of original and augmented models on targeted and control sets.
- `targeted_vs_control.csv`, `targeted_vs_control_bootstrap.csv`: targeted vs control drops and their paired bootstrap.
- `targeted_changed_comments.csv`: flip rate and recall drop on changed comments only.
- `targeted_model_bootstrap.csv`: paired bootstrap between models on targeted noise.
- `targeted_aug_comparison.csv`, `targeted_aug_bootstrap.csv`: original vs augmented on targeted and control noise.
- `targeted_aug_comparison_matched.csv`, `targeted_aug_bootstrap_matched.csv`: the same at val-matched thresholds.
- `sensitivity_equal_counts.csv`: targeted - control gaps with equal word counts.
- `sensitivity_equal_counts_pairs.csv`: model-vs-model gaps on targeted noise with equal word counts.
- `sensitivity_no_odd_multi.csv`, `sensitivity_no_odd_multi_pairs.csv`: multi vs single drops and model gaps without odd forms.
- `sensitivity_no_odd_targeted.csv`, `sensitivity_no_odd_targeted_pairs.csv`: targeted - control gaps and model gaps without odd forms.
- `sensitivity_aug_gain_by_source.csv`: augmentation gain on targeted noise, attested-only vs multi-change-only comments.

**Romanization habits (04 §13)**
- `romanization_habits.csv`: per spelling alternation, pairs and rate per 1,000 pairs in Dakshina and BanTH, log2 ratio, Fisher p and BH q.
- `romanization_types.csv`: share of pairs per rule type in each source, with Fisher p and BH q.
- `romanization_habits_shared_words.csv`: the same test on Bangla words found in both sources.

**Robustness methods (05 §14)**
- `calib_rules.csv`: calibrated rules (Dakshina rules with BanTH weights + BanTH-only rules); testing only.
- `calib_checks.csv`: odd forms, same-word check, % seen in train, letters changed, distance to real (25%).
- `calib_realism_train.csv`: % of new spellings found in BanTH train for rules, multi-change, calibrated.
- `method_eval_reference_summary.csv`: original models on the whole suite, mean and std of all metrics.
- `method_eval_reference_drops.csv`: bootstrap 95% CI of each original model's macro-F1 drop.
- `method_eval_reference_vs_xlmr.csv`: paired bootstrap of drop vs XLM-R for the other original models.
- `calib2_rule_filter.csv`: each BanTH-only rule with supporting and clean train pairs and the keep decision (automatic filter, not yet human-reviewed).
- `calib2_rules.csv`: calib2 rule table (Dakshina rules with BanTH weights + kept BanTH-only rules); testing only.
- `calib2_checks.csv`: odd forms, digraph-splitting forms, same-word check, % seen in train, letters changed, distance to real, words left unchanged (rules, multi-change, calibrated, calib2; 25%).
- `calib2_realism_train.csv`: % of new spellings found in BanTH train, including calib2.
- `method_comparison.csv`: all Phase 2b results, one row per method, model, noise and rate (originals, M0_ensemble, M1_phonetic_key, M5_subword_reg, M4_consistency, augmentation_posthoc, M10_phonetic_consistency and M10_ablation_lambda0; column `collapsed_runs_excluded` names excluded collapsed runs, F16.11; column `note` marks the M5 rows as a one-seed observation, F17.6).

**M0 ensemble baseline (05 §15)**
- `m0_weights_val.csv`: val macro-F1 per weight and seed pairing for each ensemble, and the mean.
- `m0_thresholds.csv`: val-matched thresholds of each ensemble run for each member, with val % predicted hate.
- `m0_summary.csv`, `m0_drops.csv`: members and all ensemble versions on the 43 sets (mean, std, drop CIs).
- `m0_vs_members.csv`: paired bootstrap of drop(ensemble version) - drop(member) for every member.
- `m0_vs_best_member.csv`: the same gap vs the best member (smallest drop) at each setting.
- `m0_clean.csv`: clean macro-F1 of each ensemble version minus its best clean member (paired bootstrap).
- `m0_success.csv`: success rule per ensemble and version (fair types significant, clean check, works).

**M1 phonetic key (05 §16)**
- `m1_collisions.csv`: per key level, train words with a reliable reading, keys, useful merges and collisions.
- `m1_collision_examples.csv`: 20 colliding word pairs per level (same key, different main Bangla reading).
- `m1_tfidf_tuning_val.csv`: val macro-F1 per C for the six keyed TF-IDF models.
- `m1_level_choice_val.csv`: clean and noisy val macro-F1 of original and keyed TF-IDF models (level choice).
- `m1_bilstm_history_seed42.csv`, `m1_bilstm_history_seed43.csv`, `m1_bilstm_history_seed44.csv`: keyed BiLSTM training curves.
- `m1_thresholds.csv`: val-matched thresholds of each keyed model run, with val % predicted hate.
- `m1_summary.csv`, `m1_drops.csv`: original and keyed models on the 43 sets (mean, std, drop CIs).
- `m1_vs_original.csv`: paired bootstrap of drop(keyed) - drop(original), at 0.5 and threshold matched.
- `m1_clean.csv`: clean macro-F1 of each keyed model minus its original (paired bootstrap).
- `m1_success.csv`: success rule per keyed model and version.
- `m1_k25_collisions.csv`, `m1_k25_collision_examples.csv`: collision check at K1, K2, K2.5, K3, and 20 K2.5 colliding word pairs.
- `m1_k25_tfidf_tuning_val.csv`, `m1_k25_level_choice_val.csv`: K2.5 TF-IDF val tuning and the four-level val choice.
- `m1_k25_thresholds.csv`, `m1_k25_summary.csv`, `m1_k25_drops.csv`, `m1_k25_vs_original.csv`, `m1_k25_clean.csv`, `m1_k25_success.csv`: K2.5 TF-IDF vs original on the 43 sets.
- `m1_xlmr_history_K2_seed42.csv`: keyed XLM-R training curve (seed 42).
- `m1_xlmr_seed42_summary.csv`, `m1_xlmr_seed42_vs_original.csv`, `m1_xlmr_seed42_clean.csv`, `m1_xlmr_seed42_success.csv`: keyed XLM-R seed 42 vs original XLM-R seed 42 (preliminary).
- `m1_xlmr_history_K2_seed43.csv`, `m1_xlmr_history_K2_seed44.csv`: keyed XLM-R training curves (seed 43 collapsed).
- `m1_xlmr_collapse_check.csv`: collapse check of every XLM-R run (original, augmented, keyed): lowest train loss, best val macro-F1, val % predicted hate, collapsed.
- `m1_xlmr_thresholds.csv`, `m1_xlmr_summary.csv`, `m1_xlmr_drops.csv`, `m1_xlmr_vs_original.csv`, `m1_xlmr_clean.csv`, `m1_xlmr_success.csv`: keyed XLM-R vs original XLM-R on the non-collapsed seeds (42, 44), final.
- `m1_xlmr_all_seeds.csv`: the same evaluation with all 3 seeds, the collapsed seed 43 included (transparency only, not used for conclusions).

**M5 subword regularization (05 §17)**
- `m5_sampler_check.csv`: per alpha and word, total variation distance of split distributions, our sampler vs sentencepiece and sentencepiece vs itself.
- `m5_split_examples.csv`: 10 frequent train words, normal split and 3 sampled splits per alpha.
- `m5_split_stats.csv`: pieces per val word, % of words split differently, tokens per train text, % of texts cut, per alpha.
- `m5_history_a0.1_seed42.csv`: version 1 training curve (sentencepiece sampler, not reproducible, collapsed).
- `m5_sr2_history_a0.1_seed42.csv`, `m5_sr2_history_a0.3_seed42.csv`: version 2 training curves, with free RAM and GPU memory per epoch and before each save.
- `m5_training_curves.csv`: train loss, val macro-F1 and minutes per epoch of the original XLM-R seed 42 and every M5 run.
- `m5_collapse_check.csv`: collapse check of every M5 run with its version label.
- `m5_alpha_choice_val.csv`: clean and noisy val macro-F1, val % predicted hate and drops (alpha choice).
- `m5_seed42_obs_thresholds.csv`, `m5_seed42_obs_summary.csv`, `m5_seed42_obs_drops.csv`, `m5_seed42_obs_vs_original.csv`, `m5_seed42_obs_clean.csv`, `m5_seed42_obs_success.csv`: sr2 alpha 0.1 seed 42 vs original XLM-R seed 42 on the 43 sets (one seed, observation only; column `note`).
- `m5_seed42_obs_seen_unseen.csv`, `m5_seed42_obs_extra_flips.csv`: Section 8 seen vs unseen analysis for the same two models (flip rate and hate recall drop per group; extra flips with paired bootstrap CI).

**M4 consistency training (05 §18)**
- `m4_bilstm_history_l0.5_seed42.csv`, `m4_bilstm_history_l1_seed42.csv`, `m4_bilstm_history_l2_seed42.csv`, `m4_bilstm_history_l0.5_seed43.csv`, `m4_bilstm_history_l0.5_seed44.csv`: consistency BiLSTM training curves (loss, cross-entropy part, KL per pair, val macro-F1, minutes, free RAM and GPU memory).
- `m4_lambda_choice_val.csv`: clean and noisy val macro-F1, val % predicted hate and mean drop (lambda choice, seed 42).
- `m4_bilstm_collapse_check.csv`, `m4_bilstm_training_curves.csv`: collapse check and all training curves of the consistency BiLSTM runs.
- `m4_bilstm_thresholds.csv`, `m4_bilstm_summary.csv`, `m4_bilstm_drops.csv`, `m4_bilstm_vs_reference.csv`, `m4_bilstm_clean.csv`, `m4_bilstm_success.csv`: consistency BiLSTM vs original and augmented BiLSTM on the 43 sets + the targeted attested part (noise `targeted_att`).
- `m4_xlmr_history_l1_seed42.csv`, `m4_xlmr_history_l1_seed43.csv`, `m4_xlmr_history_l1_seed44.csv`: consistency XLM-R training curves (loss, cross-entropy part, KL per pair, val macro-F1, minutes, free RAM and GPU memory per epoch and before each save).
- `m4_xlmr_val.csv`, `m4_xlmr_training_curves.csv`: clean val macro-F1, val drops, val % predicted hate and collapse check of the original, augmented and consistency XLM-R; training curves.
- `m4_xlmr_thresholds.csv`, `m4_xlmr_summary.csv`, `m4_xlmr_drops.csv`, `m4_xlmr_vs_reference.csv`, `m4_xlmr_clean.csv`, `m4_xlmr_success.csv`: consistency XLM-R vs original and augmented XLM-R on the 43 sets + the targeted attested part.
- `m4_xlmr_seen_unseen.csv`, `m4_xlmr_extra_flips.csv`: Section 8 seen vs unseen analysis for the original, augmented and consistency XLM-R (mean over 3 seeds; extra flips with bootstrap CI).
- `m10_decision.csv`: M10 rule per model (some gain from M1 and from M4; build M10 or not).
- `posthoc_aug_thresholds.csv`, `posthoc_aug_summary.csv`, `posthoc_aug_drops.csv`, `posthoc_aug_vs_original.csv`, `posthoc_aug_clean.csv`, `posthoc_aug_success.csv`: post-hoc check of the four Section 9 augmented models vs their originals with the Phase 2b success rule and M4's fair types (05 §18.6; column `note`).

**M10 phonetic-consistency training (05 §19)**
- `m10_xlmr_history_l1_seed42.csv`, `m10_xlmr_history_l1_seed43.csv`, `m10_xlmr_history_l1_seed44.csv`: M10 XLM-R training curves (loss, cross-entropy part, KL, val macro-F1, minutes, free RAM and GPU memory).
- `m10_xlmr_val.csv`, `m10_xlmr_training_curves.csv`: clean val macro-F1, val drops, val % predicted hate and collapse check of the original, M4 and M10 XLM-R; training curves.
- `m10_xlmr_thresholds.csv`, `m10_xlmr_summary.csv`, `m10_xlmr_drops.csv`, `m10_xlmr_vs_reference.csv`, `m10_xlmr_clean.csv`, `m10_xlmr_success.csv`: M10 XLM-R vs the original and the M4 consistency XLM-R on the 43 sets + the targeted attested part.
- `m10_xlmr_seen_unseen.csv`, `m10_xlmr_extra_flips.csv`: Section 8 seen vs unseen analysis for the original, M4 and M10 XLM-R (mean over 3 seeds; extra flips with bootstrap CI).
- `m10_ablation_history_seed42.csv`, `m10_ablation_history_seed43.csv`, `m10_ablation_history_seed44.csv`: training curves of the M10 ablation (lambda 0, same views; KL logged, not used).
- `m10_ablation_val.csv`: clean val macro-F1, val drops, val % predicted hate and collapse check of M10 and its ablation.
- `m10_ablation_seed42.csv`: seed 42 clean test, M10 vs ablation (recorded only).
- `m10_ablation_thresholds.csv`, `m10_ablation_summary.csv`, `m10_ablation_drops.csv`, `m10_ablation_vs_reference.csv`, `m10_ablation_clean.csv`: M10 vs ablation and ablation vs original XLM-R on the 43 sets + the targeted attested part.
- `m10_ablation_precision.csv`: clean test hate precision and recall differences (paired bootstrap).
- `m10_ablation_reading.csv`: pre-registered reading (consistency term vs extra views), threshold 0.5 and matched.

**Training-length audit (all notebooks, from the saved histories)**
- `training_length_audit.csv`: every trained BiLSTM and XLM-R run (and 3 crashed tries): max epochs allowed, patience, epoch stopped, best epoch, stop reason, collapse, val in the last 2 epochs, still improving at the stop, cut short, and for XLM-R the learning rate (fraction of peak) at the stop and at the best epoch (C26).

**TB-OLID, second dataset (06 §20)**
- `tbolid_label_counts.csv`: count and % of every label value (offensive, target, transliterated vs code-mixed) per official file.
- `tbolid_text_quality.csv`: Latin vs Bangla-script letters, comments with Bangla script, lost characters ("???") or emoji, words per comment, duplicates; TB-OLID and BanTH.
- `tbolid_class_balance.csv`: comments and offensive % per split (train / val / test).
- `tbolid_overlap.csv`: duplicates within TB-OLID, texts in two splits, texts shared with BanTH.
- `tbolid_vocab_overlap.csv`: % of test word tokens in BanTH train and with a BanTH attested spelling pair (TB-OLID vs BanTH).
- `tbolid_keyword_candidates.csv`: words of TB-OLID train with their offensive log-odds (at least 10 comments; for the targeted-noise plan).
- `tbolid_label_comparison.csv`: what counts as positive in BanTH and TB-OLID, positive % per split, TB-OLID offensive comments by target.

**TB-OLID in-domain models (06 §21)**
- `tbolid_tfidf_tuning_val.csv`: TB-OLID val macro-F1 of word and char TF-IDF for every C.
- `tbolid_bilstm_history_seed42.csv`, `tbolid_bilstm_history_seed43.csv`, `tbolid_bilstm_history_seed44.csv`, `tbolid_xlmr_history_seed42.csv`, `tbolid_xlmr_history_seed43.csv`, `tbolid_xlmr_history_seed44.csv`: training histories per epoch.
- `tbolid_collapse_check.csv`: collapse rule per BiLSTM and XLM-R run (min train loss, best val, val % offensive).
- `tbolid_scores_seeds.csv`, `tbolid_model_scores.csv`: clean TB-OLID test scores per run and mean ± std per model (accuracy, macro and weighted F1, offensive precision and recall, ROC-AUC, PR-AUC, % predicted offensive, confusion counts).
- `tbolid_paper_baselines.csv`: TB-OLID paper Table 3 next to our scores and the computed majority class.
- `tbolid_model_pairwise.csv`: clean macro-F1 differences between the in-domain models (paired bootstrap).

**TB-OLID noise and in-domain robustness (06 §22)**
- `tbolid_keywords_train.csv`: top 300 TB-OLID train words by offensive log-odds with rank (top 100 = targeted noise).
- `tbolid_keyword_overlap.csv`: key-word lists 68 / 100 / 300: minimum log-odds and count, English words, overlap with BanTH key words, BanTH attested spellings.
- `tbolid_noise_overview.csv`: per noise type and rate: words and comments changed, letters per word, share of chosen words changed, attested share, new spellings seen in train.
- `tbolid_indomain_summary.csv`, `tbolid_indomain_drops.csv`, `tbolid_indomain_vs_xlmr.csv`: shared evaluation of the in-domain models on the 67 TB-OLID sets.
- `tbolid_targeted_vs_control.csv`: targeted minus matched-control drop (paired bootstrap) for 68 / 100 / 300 key words.
- `tbolid_vs_banth_drops.csv`: macro-F1 drops with CIs, same architecture on BanTH (Section 14) and TB-OLID.

**Cross-dataset test (06 §23)**
- `tbolid_cross_thresholds.csv`: BanTH models' thresholds matched on TB-OLID val, val % offensive and val macro-F1 before and after.
- `tbolid_cross_clean_seeds.csv`, `tbolid_cross_clean.csv`: clean TB-OLID scores of in-domain and BanTH models (threshold 0.5 and matched).
- `tbolid_cross_clean_gaps.csv`: clean macro-F1, BanTH model minus TB-OLID model (paired bootstrap).
- `tbolid_recall_by_target.csv`: offensive recall by target type (individual, group, untargeted) for every model.
- `tbolid_cross_summary.csv`, `tbolid_cross_drops.csv`, `tbolid_cross_vs_reference.csv`: shared evaluation of all models on the TB-OLID suite; BanTH vs TB-OLID model and vs BanTH XLM-R; column `test` marks weaker tests.
- `tbolid_cross_targeted_vs_control.csv`: targeted minus control for the BanTH models.
- `tbolid_reverse_clean.csv`: TB-OLID models on the clean BanTH test (threshold 0.5 and matched on BanTH val), BanTH models for comparison.

**TB-OLID XLM-R training length (06 §24)**
- `tbolid_xlmr_long_history_seed42.csv`, `tbolid_xlmr_long_history_seed43.csv`, `tbolid_xlmr_long_history_seed44.csv`: long-schedule training histories.
- `tbolid_xlmr_long_audit.csv`: epochs run, best epoch, stop reason, cap hit while improving, learning-rate fraction (4-epoch and long runs).
- `tbolid_xlmr_long_collapse_check.csv`, `tbolid_xlmr_long_decision.csv`: collapse rule per long run; mean clean val, 4 epochs vs long, and the main TB-OLID XLM-R.
- `tbolid_xlmr_long_scores.csv`: clean TB-OLID test scores per run, 4-epoch and long.
- `tbolid_long_pairwise.csv`: clean macro-F1, other models vs long XLM-R and long vs 4-epoch (paired bootstrap).
- `tbolid_long_indomain_summary.csv`, `tbolid_long_indomain_drops.csv`, `tbolid_long_indomain_vs_xlmr.csv`: shared evaluation with the long XLM-R as reference.
- `tbolid_long_targeted_vs_control.csv`, `tbolid_long_vs_banth_drops.csv`: long XLM-R key words vs control; drops on BanTH vs TB-OLID.
- `tbolid_long_cross_clean_gaps.csv`, `tbolid_long_cross_vs_reference.csv`: BanTH XLM-R minus long TB-OLID XLM-R, clean and drops.
- `tbolid_long_recall_by_target.csv`, `tbolid_long_reverse_clean.csv`: long XLM-R recall by target; on the clean BanTH test.

**Step 11 pre-registration checks**
- `tlit_pretraining_overlap.csv`: comments of each BanTH and TB-OLID split that also appear in BanglaTLit-PT, the pre-training corpus of the tlit encoder (exact match after cleaning, and letters-only match for texts of 15+ letters).

**Step 11a: two more transformers (06 §28)**
- `step11_memory_probe.csv`: peak GPU memory of one training step per model.
- `tlit_history_seed42.csv`, `tlit_history_seed43.csv`, `tlit_history_seed44.csv`, `hatebert_history_seed42.csv`, `hatebert_history_seed43.csv`, `hatebert_history_seed44.csv`, `tbolid_tlit_history_seed42.csv`, `tbolid_tlit_history_seed43.csv`, `tbolid_tlit_history_seed44.csv`, `tbolid_hatebert_history_seed42.csv`, `tbolid_hatebert_history_seed43.csv`, `tbolid_hatebert_history_seed44.csv`: training histories.
- `step11_subword_diagnosis.csv`: tokens per word, % of comments cut at 128 tokens and % unknown tokens, clean vs noisy, XLM-R/tlit and HateBERT tokenizers.
- `step11_collapse_check.csv`: collapse rule per run.
- `step11_thresholds.csv`: thresholds matched to XLM-R's val share (same seed).
- `step11_clean_seeds.csv`, `step11_clean_scores.csv`: clean test scores per run and mean ± std with bootstrap CI (BanTH and TB-OLID, with the original models).
- `step11_clean_pairwise.csv`: clean macro-F1 gaps vs XLM-R, char TF-IDF and each other (paired bootstrap).
- `step11_banth_summary.csv`, `step11_banth_drops.csv`, `step11_banth_vs_reference.csv`, `step11_banth_targeted_vs_control.csv`: shared evaluation on the BanTH suite.
- `step11_tbolid_summary.csv`, `step11_tbolid_drops.csv`, `step11_tbolid_vs_reference.csv`, `step11_tbolid_targeted_vs_control.csv`: shared evaluation on the TB-OLID suite.
- `step11_seen_unseen.csv`: flips on seen vs unseen new spellings (BanTH train and BanglaTLit-PT splits), extra flips vs XLM-R with bootstrap CI.
- `step11_overlap_sensitivity.csv`: tlit gaps on the full BanTH test and without the 57 comments that appear in BanglaTLit-PT.

**Step 11b: robustness methods for tlit (06 §29)**
- `tlit_m10_history_l1_seed42.csv`, `tlit_m10_history_l1_seed43.csv`, `tlit_m10_history_l1_seed44.csv`: tlit M10 training histories (train CE, KL, val macro-F1).
- `tlit_m10_val.csv`: collapse check and clean val macro-F1 per run, vs tlit of the same seed; seed-42 decision.
- `tlit_m10_thresholds.csv`, `tlit_m10_summary.csv`, `tlit_m10_drops.csv`, `tlit_m10_vs_reference.csv`, `tlit_m10_clean.csv`, `tlit_m10_success.csv`: tlit M10 vs tlit (success rule) and vs the XLM-R M10 (descriptive).
- `tlit_m10_extra_flips.csv`: seen vs unseen extra flips, M10 minus tlit.
- `tlit_m0_weights_val.csv`, `tlit_m0_thresholds.csv`, `tlit_m0_summary.csv`, `tlit_m0_drops.csv`, `tlit_m0_vs_members.csv`, `tlit_m0_vs_best_member.csv`, `tlit_m0_clean.csv`, `tlit_m0_success.csv`: M0 ensembles of char TF-IDF and tlit.

**Post-hoc: hate recall drop under M10 (06 §30)**
- `m10_recall_drop_posthoc.csv`: paired bootstrap of hate recall drop, M10 minus the clean model of the same seed (XLM-R and tlit), fair types, threshold 0.5 and matched, with per-seed gaps (column `note`: post-hoc).

**Step 12: zero-shot LLM check, local models (06 §31)**
- `step12_val_subset_ids.csv`, `step12_test_subset_ids.csv`: fixed subsets (id, label; test also `kw_changed`), seed 42.
- `step12_llm_val_probabilities.csv`, `step12_llm_probabilities.csv`: P(hate) and yes/no probability mass per comment (no text).
- `step12_prompt_choice.csv`, `step12_run_log.csv`: val macro-F1 of the 3 prompts and the chosen prompt; smoke tests, speed, GPU memory, disk and deletions.
- `step12_thresholds.csv`, `step12_summary.csv`, `step12_drops.csv`, `step12_vs_reference.csv`, `step12_clean.csv`: shared evaluation on the subset, LLMs vs XLM-R and char TF-IDF (tlit descriptive).
- `step12_recall_vs_reference.csv`, `step12_targeted_vs_control.csv`: hate recall drop gaps; key words vs matched control.

**Step 14: final method round (06 §33; `src/kw_aug.py`, `src/byt5.py`)**
- `kwaug_rule_split.csv`: the 391 Dakshina rules with their group (both directions of one change at one position) and half (train 196 / test 195; seed 0).
- `step14_smoke_test.csv`: Stage 1 smoke test (1 epoch on 500 comments, no model saved): loss, seconds, GPU memory, ByT5 memory probes; rows marked valid or superseded.

**Step 13: paper figures (06 §32; `src/figures.py`)**
- `paper_fig1_keyword_vs_control.csv` -> `figures/paper/fig1_keyword_vs_control.png`: extra macro-F1 drop of key words over the matched control at 100% [95% CI] and recall drops, BanTH (6 models), TB-OLID (6 models), BanTH 500-comment subset with the 2 LLMs.
- `paper_fig2_drop_vs_words.csv` -> `figures/paper/fig2_drop_vs_words.png`: macro-F1 and hate recall drop vs actual % of words changed, BanTH, 4 models, 6 noise types.
- `paper_fig3_method_summary.csv` -> `figures/paper/fig3_method_summary.png`: Phase 2b methods, clean change and robustness gain (random 50%, attested 50%, key words 100%) [95% CI], threshold 0.5 (M5 left out: failed on val).

**TB-OLID robustness methods (06 §25-27)**
- `tbolid_aug_bilstm_history_seed42.csv`, `tbolid_aug_bilstm_history_seed43.csv`, `tbolid_aug_bilstm_history_seed44.csv`, `tbolid_aug_xlmr_long_history_seed42.csv`, `tbolid_aug_xlmr_long_history_seed43.csv`, `tbolid_aug_xlmr_long_history_seed44.csv`, `tbolid_m1_bilstm_history_seed42.csv`, `tbolid_m1_bilstm_history_seed43.csv`, `tbolid_m1_bilstm_history_seed44.csv`, `tbolid_m10_history_l1_seed42.csv`: training histories.
- `tbolid_s5_collapse_check.csv`, `tbolid_m10_collapse_check.csv`: collapse rule per augmented, keyed and M10 run.
- `tbolid_m1_tfidf_tuning_val.csv`: keyed word TF-IDF val macro-F1 per C.
- `tbolid_aug_*.csv`, `tbolid_m1_*.csv` (`thresholds`, `summary`, `drops`, `vs_original`, `clean`, `success`): augmentation and M1 vs the original TB-OLID models.
- `tbolid_m10_success.csv`: M10 status (not evaluated: seed 42 collapsed).
- `tbolid_m0_weights_val.csv`, `tbolid_m0_thresholds.csv`, `tbolid_m0_summary.csv`, `tbolid_m0_drops.csv`, `tbolid_m0_vs_members.csv`, `tbolid_m0_vs_best_member.csv`, `tbolid_m0_clean.csv`, `tbolid_m0_success.csv`: M0 ensembles on TB-OLID.
- `tbolid_transfer_thresholds.csv`, `tbolid_transfer_summary.csv`, `tbolid_transfer_drops.csv`, `tbolid_transfer_vs_original.csv`, `tbolid_transfer_clean.csv`, `tbolid_transfer_success.csv`: BanTH augmented and M10 models vs their BanTH originals on TB-OLID.
- `tbolid_stage5_success.csv`: every Stage 5 success verdict; `tbolid_method_comparison.csv`: all Stage 5 method rows (as `method_comparison.csv`).

**Figures (`results/figures/`)**
- `class_balance.png`, `text_length_distribution.png`, `top30_words_per_class.png`: data exploration (01 §2).
- `confusion_tfidf_test.png`, `confusion_bilstm_test.png`, `confusion_xlmr_test.png`: test confusion matrices (01 §4-6).
- `bilstm_training_curve.png`, `bilstm_tuning_val.png`: BiLSTM training and tuning curves (01 §5).
- `spelling_rule_types.png`: spelling pairs per rule type (02 §7).
- `bias_main.png`: macro-F1 drop vs % of words changed, per model and noise type (02 §8).
- `aug_summary.png`: macro-F1 drop, original vs augmented (03 §9.3).
- `edit_distance_comparison.png`: letters changed per word, real vs ours (04 §10).
- `multi_edit_distance_match.png`: real target vs multi-change vs single rules (04 §11).
- `romanization_habits.png`: alternations most typical of BanTH vs Dakshina (04 §13).
- `tbolid_confusion_matrices.png`: clean TB-OLID test confusion matrices of the 4 in-domain models (06 §21).
- `step11_confusion_matrices.png`: clean BanTH and TB-OLID confusion matrices of tlit and HateBERT, seed 42 (06 §28).

Not tracked (gitignored): files with comment text (`bilstm_val_errors.csv`, `char_types_train.csv`,
`label_check_sample.csv`, `results/human/`), prediction caches (`noisy_predictions*.csv`,
`noisy_probabilities.csv`, `noisy_probabilities_targeted.csv`, `method_eval_predictions.csv`,
`method_eval_probabilities.csv`, `m1_val_probabilities.csv`, `m5_val_probabilities.csv`,
`m5_rules_probabilities.csv`, `m4_val_probabilities.csv`, `m4_rules_probabilities.csv`,
`m10_val_probabilities.csv`, `tbolid_probabilities.csv`, `tbolid_val_probabilities.csv`,
`tbolid_reverse_probabilities.csv`, `step11_banth_probabilities.csv`, `step11_banth_val_probabilities.csv`,
`step11_rules_probabilities.csv`), and
`tfidf_word_top_tokens.csv`
(caught by the `*token*` secrets pattern).
