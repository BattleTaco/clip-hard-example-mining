# VMMRdb label-noise spot check (review item B2)

Date: 2026-12-06. Read-only manual inspection; no models run, no repo files changed.

## Method

- Source: `artifacts/vmmrdb/split.json` test_ids (n=8597), labels from `manifest.csv`, predictions from
  `preds/clip_mining/seed0_round3.npy` (the model under review) and, for reference only,
  `preds/random/seed0_round3.npy`.
- Classes: dodge_ram_1500 (y=33, 88 test imgs, 50 wrong), ford_f250 (y=39, 87 test, 46 wrong),
  chevrolet_tahoe (y=22, 86 test, 59 wrong), honda_civic_coupe (y=51, 87 test, 54 wrong).
- Sampling: one `numpy.random.default_rng(0)` generator, `choice(wrong_indices, 12, replace=False)` applied to
  the four classes in the order listed above (so the draws are sequential from one stream). The 8 ford_f250
  controls were drawn with a fresh `default_rng(0)` from the correctly classified indices. Rows are sorted by id.
- Each image was viewed once by eye (one reviewer, no second opinion). Judgements:
  - **Label OK?** yes / no / unsure: is the folder label plausible for the vehicle shown. For the Civic coupe
    class, body style must be visible to say "yes" with confidence.
  - **Usable view?** yes = exterior view showing identifying features; limited = rear-only, tight crop, or a view
    that hides the cue that separates the class from its sibling (e.g. coupe vs sedan); no = interior, wheel
    close-up, sign, etc. (none found).
  - **Look-alike?** sibling = predicted class is a near-identical sibling (same body/platform, differs mainly
    by badge, payload rating, length, or grille); partial = same segment/broad shape but visually separable;
    no = clearly different vehicle.
- "Random pred" is the random-acquisition seed-0 round-3 prediction for the same image, included only as context.

## dodge_ram_1500 (12 misclassified)

| id | clip_mining pred | random pred | Label OK? | Usable view? | Look-alike? | Note |
|---|---|---|---|---|---|---|
| dodge_ram_1500_1990\1990 Dodge Ram_00N0N_lI9MjJ57uNC_600x450.jpg | chevrolet_s10 | ford_f250 | **no** | yes | partial | Grille badge shows a Ram 50 (Mitsubishi-built compact pickup), not a full-size Ram; S10 is a reasonable compact-pickup confusion |
| dodge_ram_1500_1990\1990 Dodge ram_00q0q_iwU7VgkOww5_600x450.jpg | ford_f150 | chevrolet_blazer | yes | yes | partial | First-gen full-size Dodge pickup, front 3/4, clear |
| dodge_ram_1500_1996\1996 dodge ram 1500_00C0C_a7XzDknUXND_600x450.jpg | dodge_ram_2500 | dodge_ram_2500 | yes | yes | sibling | 2nd-gen Ram regular cab with topper, rear 3/4; 1500/2500 share the body |
| dodge_ram_1500_1997\1997 dodge ram 1500_00P0P_j8z9dtmYViP_600x450.jpg | dodge_ram_2500 | dodge_ram_2500 | yes | limited | sibling | Straight rear view, lifted 4x4; 1500 vs 2500 not separable from the tailgate |
| dodge_ram_1500_1998\1998 Dodge Ram_00t0t_iWEJ5e7J591_600x450.jpg | dodge_ram_2500 | dodge_ram_2500 | unsure | yes | sibling | 2nd-gen extended cab; wheels look like heavy-duty 8-lug style, so may actually be a 2500 |
| dodge_ram_1500_1999\1999 Dodge Ram 1500 SLT Laramie_01717_kb3c9DgpcTv_600x450.jpg | dodge_ram_2500 | dodge_dakota | yes | limited | sibling | Rear view with a hand in the foreground occluding the bumper area |
| dodge_ram_1500_2001\2001 Dodge ram 1500_00J0J_bZ8pD2J8ghv_600x450.jpg | ford_explorer | ford_f350 | yes | limited | no | Dark, low-light rear 3/4 of a 2nd-gen Ram 4x4 with other vehicles overlapping |
| dodge_ram_1500_2002\2002 dodge ram 1500_00909_iPF85YUEvDj_600x450.jpg | chevrolet_silverado | dodge_ram_2500 | yes | limited | partial | 3rd-gen Ram, straight rear view, low resolution |
| dodge_ram_1500_2004\2004 Dodge ram 1500_00w0w_f91YRTW0NAl_600x450.jpg | gmc_sierra_1500 | dodge_dakota | yes | limited | partial | 3rd-gen Ram rear view; light bar on cab |
| dodge_ram_1500_2006\2006 dodge ram 1500_00w0w_g1z58iS7hTX_600x450.jpg | dodge_ram_2500 | dodge_ram_1500 | unsure | yes | sibling | Mega Cab, lifted; fender badging suggests a heavy-duty diesel trim, could be a 2500 |
| dodge_ram_1500_2010\2010 dodge ram 1500_00v0v_haIwP4QfbNk_600x450.jpg | dodge_ram_2500 | dodge_durango | yes | yes | sibling | 4th-gen Ram 1500 crew cab, side view, clear |
| dodge_ram_1500_2014\2014 Dodge Ram_01313_jJUhowTilir_600x450.jpg | dodge_ram_2500 | dodge_ram_1500 | unsure (lean no) | yes | sibling | Straight front; tall HD-style grille, large bumper, and tow mirrors suggest a 2500/3500 |

Counts: label yes 8 / no 1 / unsure 3 (all three lean toward "actually a heavy-duty Ram"). Usable yes 7 / limited 5 / no 0.
Look-alike sibling 7 / partial 4 / no 1.

## ford_f250 (12 misclassified)

| id | clip_mining pred | random pred | Label OK? | Usable view? | Look-alike? | Note |
|---|---|---|---|---|---|---|
| ford_f250_1967\1967 Ford F-250 F250_00O0O_12c5m2SkBBW_600x450.jpg | chevrolet_s10 | chevrolet_s10 | unsure | yes | no | 1967 Ford F-series long bed, side profile; aftermarket wheels so F-100 vs F-250 cannot be confirmed |
| ford_f250_1977\1977 Ford f250 highboy_00q0q_aqa0qv8t8qd_600x450.jpg | toyota_tundra | ford_ranger | yes | yes | partial | 1970s F-series 4x4 with push bar, front 3/4, dim lighting |
| ford_f250_1987\ford_f250_1987_5.jpg | ford_f150 | ford_f150 | unsure | limited | sibling | Small rear view with topper; F-150/F-250 identical from behind |
| ford_f250_1994\ford_f250_1994_6.jpg | ford_f150 | ford_f150 | yes | limited | sibling | Tight crop of front/side of a 1992-96 F-series ext cab |
| ford_f250_1999\1999 Ford f250_01313_g7itNzOA9aQ_600x450.jpg | ford_f350 | chevrolet_blazer | yes | yes | sibling | 1st-gen Super Duty ext cab, front 3/4, clear; F-250/F-350 share sheet metal |
| ford_f250_2002\2002 Ford F-250_00Y0Y_czcuizeQQg1_600x450.jpg | ford_f350 | dodge_ram_2500 | yes | yes | sibling | Super Duty crew cab, heavily lifted |
| ford_f250_2004\ford_f250_2004_42.jpg | ford_f150 | ford_f150 | yes | limited | sibling | Super Duty tailgate, rear view only |
| ford_f250_2004\ford_f250_2004_44.jpg | toyota_tacoma | ford_f250 | yes | limited | partial | Super Duty rear view only |
| ford_f250_2004\ford_f250_2004_53.jpg | ford_f150 | ford_f250 | yes | limited | sibling | Rear view; F-250 badge visible on tailgate, label confirmed |
| ford_f250_2006\ford_f250_2006_34.jpg | ford_f350 | ford_f350 | yes | yes | sibling | 2005-07 Super Duty straight front, lifted |
| ford_f250_2008\2008 Ford F250_00808_lUIVDOSk9IR_600x450.jpg | ford_f350 | ford_f350 | yes | yes | sibling | 2008-10 Super Duty ext cab FX4, clean side 3/4 |
| ford_f250_2016\2016 Ford f250_00202_kdXsYWkpgyo_600x450.jpg | ford_f350 | ford_f250 | yes | yes | sibling | 2011-16 Super Duty crew cab, side profile, lifted |

Counts: label yes 10 / no 0 / unsure 2. Usable yes 7 / limited 5 / no 0. Look-alike sibling 9 / partial 2 / no 1.
All 5 F-350 predictions are single-rear-wheel Super Duty trucks; I could not find any visual cue that separates them
from an F-350 SRW (the difference is mainly badging and ratings).

### ford_f250 control: 8 correctly classified

| id | pred | random pred | Label OK? | Usable view? | Note |
|---|---|---|---|---|---|
| ford_f250_1972\ford_f250_1972_0.jpg | ford_f250 | ford_f150 | yes | yes | 1967-72 F-series, rear 3/4, restored |
| ford_f250_1975\1975 Ford 250 ranger highboy_00L0L_gXrpRlQxia8_600x450.jpg | ford_f250 | ford_f250 | yes | yes | 1973-79 F-series 4x4 highboy with topper, front 3/4 |
| ford_f250_1984\1984 ford f250 4x4_00D0D_h2DufPOFWLB_600x450.jpg | ford_f250 | jeep_cherokee | yes | yes | 1980-86 F-series 4x4, front 3/4, 8-lug wheels |
| ford_f250_1993\ford_f250_1993_7.jpg | ford_f250 | ford_f250 | yes | yes | 1992-96 F-series 2WD, front 3/4, 8-lug wheels |
| ford_f250_1995\ford_f250_1995_10.jpg | ford_f250 | ford_f250 | yes | yes | 1992-96 F-series regular cab, rear 3/4, 8-lug wheels |
| ford_f250_2000\2000 Ford F250 Super Duty_00808_jpbqh7xeBBn_600x450.jpg | ford_f250 | ford_f350 | yes | yes | 1st-gen Super Duty ext cab with topper, rear 3/4 |
| ford_f250_2002\ford_f250_2002_44.jpg | ford_f250 | ford_f350 | yes | yes | 1st-gen Super Duty straight front |
| ford_f250_2005\2005 Ford F-250_00w0w_gZ2wEjBO9wJ_600x450.jpg | ford_f250 | jeep_wrangler | yes | yes | 2005-07 Super Duty crew cab with grille guard, small in frame |

Control: 8/8 labels plausible, 8/8 usable. The correct and incorrect F-250 sets look alike in label quality; the
misclassified set has more rear-only views (4/12 vs 0/8 fully rear-only).

## chevrolet_tahoe (12 misclassified)

| id | clip_mining pred | random pred | Label OK? | Usable view? | Look-alike? | Note |
|---|---|---|---|---|---|---|
| chevrolet_tahoe_1999\chevrolet_tahoe_1999_119.jpg | chevrolet_suburban | chevrolet_suburban | yes | yes | sibling | GMT400 4-door Tahoe, rear 3/4 cropped so overall length (the Suburban cue) is hard to judge |
| chevrolet_tahoe_2001\00Z0Z_9CkSdDus2iA_600x450.jpg | cadillac_escalade | ford_escape | yes | yes | sibling | GMT800 Tahoe, side profile, aftermarket wheels; Escalade shares the body |
| chevrolet_tahoe_2001\2001 Chevy tahoe_00n0n_fDLcFgAtVNn_600x450.jpg | gmc_envoy | chevrolet_suburban | yes | yes | partial | GMT800 Tahoe, clean side profile |
| chevrolet_tahoe_2001\2001 chevrolet 1500 tahoe_00n0n_kHITXUDzF2V_600x450.jpg | chevrolet_blazer | chevrolet_tahoe | yes | yes | partial | GMT800 Tahoe, front 3/4, clear |
| chevrolet_tahoe_2001\chevrolet_tahoe_2001_105.jpg | chevrolet_blazer | chevrolet_suburban | yes | limited | partial | Straight rear view; Tahoe badge visible, label confirmed |
| chevrolet_tahoe_2003\chevrolet_tahoe_2003_69.jpg | gmc_yukon_1500 | chevrolet_suburban | yes | limited | sibling | Straight rear view; Tahoe badge visible |
| chevrolet_tahoe_2005\2005 chevrolet  tahoe_00t0t_15zlRCd6pvT_600x450.jpg | gmc_yukon_1500 | gmc_yukon_1500 | yes | yes | sibling | GMT800 Tahoe, rear 3/4 |
| chevrolet_tahoe_2006\00u0u_aPfObf8hNSl_600x450.jpg | chevrolet_suburban | chevrolet_suburban | yes | yes | sibling | GMT800 Tahoe, low front 3/4; Chevy grille visible |
| chevrolet_tahoe_2007\2007 Chevrolet Tahoe_00z0z_d2naiBznL0s_600x450.jpg | dodge_charger | ford_explorer | yes | yes | no | GMT900 Tahoe, clean side profile with Tahoe badge; clear model error |
| chevrolet_tahoe_2008\chevrolet_tahoe_2008_48.jpg | gmc_yukon_1500 | nissan_xterra | yes | limited | sibling | GMT900 Tahoe, rear half only (front cut off) |
| chevrolet_tahoe_2009\2009 chevy tahoe_00k0k_c46UZvkk5H9_600x450.jpg | dodge_charger | chevrolet_malibu | yes | yes | no | GMT900 Tahoe straight front, black; clear model error |
| chevrolet_tahoe_2009\chevrolet_tahoe_2009_8.jpg | gmc_yukon_1500 | chevrolet_tahoe | yes | limited | sibling | Straight rear view; Tahoe badge and Chevy bowtie visible |

Counts: label yes 12 / no 0 / unsure 0 (4 confirmed by visible Tahoe badge). Usable yes 8 / limited 4 / no 0.
Look-alike sibling 7 / partial 3 / no 2.

## honda_civic_coupe (12 misclassified)

| id | clip_mining pred | random pred | Label OK? | Usable view? | Look-alike? | Note |
|---|---|---|---|---|---|---|
| honda_civic_coupe_1995\1995 Honda Civic Coupe EX_00707_lY8aXpz5osY_600x450.jpg | honda_civic | chevrolet_cavalier | unsure | limited | sibling | 5th-gen Civic straight front; body style not visible |
| honda_civic_coupe_1999\honda_civiccoupe_1999_26.jpg | honda_accord | honda_civic | yes | yes | partial | 6th-gen Civic EX coupe, rear 3/4; 2-door visible |
| honda_civic_coupe_2000\2000 Civic Si_00h0h_77rMkhxk0L5_600x450.jpg | ford_mustang | honda_civic | yes | yes | no | 6th-gen Civic coupe, front 3/4, aftermarket wheels |
| honda_civic_coupe_2000\honda_civiccoupe_2000_16.jpg | honda_civic | honda_civic | yes | yes | sibling | 6th-gen Civic EX, straight rear; coupe roofline/trunk visible |
| honda_civic_coupe_2000\honda_civiccoupe_2000_46.jpg | hyundai_accent | chevrolet_cavalier | yes | limited | partial | Small straight front, heavily modified (two-tone hood); Si badge implies coupe for this generation |
| honda_civic_coupe_2001\2001 honda civic coupe_01212_5GlzhqulNJM_600x450.jpg | honda_civic | honda_civic_coupe | yes | yes | sibling | 7th-gen Civic coupe, front 3/4; 2-door clearly visible, so the cue was available |
| honda_civic_coupe_2002\honda_civiccoupe_2002_2.jpg | hyundai_accent | honda_civic | unsure | limited | partial | 7th-gen Civic straight rear, small; could not tell coupe from sedan |
| honda_civic_coupe_2005\00n0n_hXgSg6jE6L3_600x450.jpg | mitsubishi_galant | honda_civic | **no** | yes | partial | 7th-gen Civic **sedan** (four doors clearly visible) filed under the coupe class |
| honda_civic_coupe_2005\2005 Honda Civic_00p0p_hFsaCB6C5JX_600x450.jpg | honda_civic | honda_civic | unsure | limited | sibling | 7th-gen Civic EX straight rear with spoiler; body style not determinable |
| honda_civic_coupe_2007\2007 Honda Civic EX Coupe_01414_cnGJ5u8GoUW_600x450.jpg | audi_a4 | pontiac_g6 | yes | yes | no | 8th-gen Civic coupe, front 3/4, clear |
| honda_civic_coupe_2008\2008 Honda Civic Si_00r0r_lcUNtOwgNMW_600x450.jpg | mazda_6 | honda_civic_coupe | yes | yes | no | 8th-gen Civic Si coupe, front 3/4, clear |
| honda_civic_coupe_2008\2008 honda civic coupe_00W0W_lolVyCAQ6lx_600x450.jpg | volkswagen_passat | mitsubishi_eclipse | yes | yes | no | 8th-gen Civic coupe, clean side profile |

Counts: label yes 8 / no 1 / unsure 3 (all three are front-only or rear-only views where coupe vs sedan cannot be
seen). Usable yes 8 / limited 4 / no 0. Look-alike sibling 4 / partial 4 / no 4.

## Totals (48 misclassified images)

| | dodge_ram_1500 | ford_f250 | chevrolet_tahoe | honda_civic_coupe | Total |
|---|---|---|---|---|---|
| Label OK: yes / no / unsure | 8 / 1 / 3 | 10 / 0 / 2 | 12 / 0 / 0 | 8 / 1 / 3 | 38 / 2 / 8 |
| Usable view: yes / limited / no | 7 / 5 / 0 | 7 / 5 / 0 | 8 / 4 / 0 | 8 / 4 / 0 | 30 / 18 / 0 |
| Look-alike: sibling / partial / no | 7 / 4 / 1 | 9 / 2 / 1 | 7 / 3 / 2 | 4 / 4 / 4 | 27 / 13 / 8 |

Control (8 correct ford_f250): label yes 8/8, usable 8/8.

## Attribution of the 48 errors (one primary cause each)

Priority order: confirmed wrong label, then probable wrong label, then sibling confusion, then everything else.

| Primary cause | n | share | notes |
|---|---|---|---|
| Label noise, confirmed | 2 | 4% | Ram 50 compact in dodge_ram_1500; Civic sedan in honda_civic_coupe |
| Label noise, probable | 3 | 6% | Three dodge_ram_1500 images that look like heavy-duty Rams (all predicted dodge_ram_2500) |
| Near-identical sibling class (label OK or not determinable) | 24 | 50% | F-250/F-350 (5), F-250/F-150 (4), Ram 1500/2500 (4), Tahoe/Yukon/Suburban/Escalade (7), Civic coupe/Civic (4) |
| Other model error, limited view | 7 | 15% | Rear-only, dark, or tight-crop views predicted as a same-segment but separable class |
| Other model error, clear view | 12 | 25% | Label OK, usable view, predicted class visibly different (e.g. Tahoe as dodge_charger, Civic coupe as audi_a4/mazda_6/vw_passat) |

Ranges, given the uncertainty:
- **Label noise: about 4-10% of errors** (2 confirmed, 3 probable). Counting every "unsure" as wrong gives an upper
  bound of 10/48 = 21%, but 5 of those 8 unsures are coupe/sedan or F-150/F-250 cases that are undeterminable from
  the view rather than suspicious, so I consider ~10% the realistic ceiling. The F-250 control found 0/8 bad labels.
- **Unusable views: ~0%.** No interior shots, wheel close-ups, or signs appeared in this sample. However 18/48 (38%)
  were limited views (mostly straight rear shots), and those overlap heavily with sibling confusions.
- **Near-identical classes: ~50-55%** of errors (24-27/48). Within that, F-250 vs F-350 SRW and rear views of Ram
  1500 vs 2500 or Tahoe vs Yukon are, in my judgement, not resolvable from the image; Civic coupe predicted as Civic
  in a clear 2-door side/front 3/4 view (1 case) and Tahoe vs Suburban in a full side view are resolvable in
  principle.
- **Genuine, avoidable model errors: ~25-40%** (12 clear-view + 7 limited-view). These concentrate in
  honda_civic_coupe (5 of the 12 clear-view errors are Civic coupes predicted as unrelated sedans/coupes) and
  chevrolet_tahoe (2 clean Tahoe views predicted as dodge_charger).

## Caveats

- Single reviewer, single pass, 12 images per class: each per-class share has a wide interval (roughly +/-25 points
  at n=12). Treat the percentages as order-of-magnitude.
- Only seed 0, final round, clip_mining. The random-acquisition model got 9 of these 48 images right, including
  2014 Ram that I flag as a probable heavy-duty truck, so "correct" under the folder label is not always visually
  correct.
- Year is collapsed in the labels; I did not check model years, only make/model/body style.
- Heavy-duty vs light-duty calls (Ram 1500 vs 2500, F-150 vs F-250) rely on wheel lug count, grille, and mirrors
  seen at 600x450 or smaller; these are judgement calls.
