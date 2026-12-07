# Near-duplicate visual check: test vs nearest pool image (VMMRdb)

Date: 2026-12-06. Read-only check, CPU numpy only.

## Method

- Embeddings: `artifacts/vmmrdb/emb_images.npy` (L2-normalized CLIP), ids from `emb_images.json`.
- For every test id (8,597), the nearest pool image (39,000) by cosine, using chunked matrix products.
- Sample: `np.random.default_rng(0)`, 15 test images with nearest-pool cosine in [0.90, 0.95) and then 10 in [0.85, 0.90).
- I opened each image and judged it by eye. **Same vehicle** means the same physical car: same color and trim, same wheels, same damage or accessories, consistent location. **Same session** means the same place, light and time, so most likely the same listing.
- Filename "title": the text before `_XXXXX_<code>_600x450.jpg` in Craigslist-style names, such as `2007 toyota tundra`. Older-style names (`make_model_year_N.jpg`) and code-only names carry no title.

## Distribution of nearest-pool cosine (all 8,597 test images)

| band | n test | same label | same folder (model+year) | same folder AND same filename title |
|---|---|---|---|---|
| >= 0.95 | 0 | - | - | - (removed by the split filter; max is 0.9499) |
| [0.90, 0.95) | 4,474 (52%) | 48.3% | 22.2% | 540 (12.1%) |
| [0.85, 0.90) | 3,736 (43%) | 40.3% | 11.4% | 141 (3.8%) |
| [0.80, 0.85) | 350 | 38.0% | 12.9% | 25 (7.1%) |
| < 0.80 | 37 | 29.7% | 5.4% | 1 |

Over half of the test set sits just below the 0.95 cutoff. For car photos CLIP cosine is high by default: a nearest neighbour at 0.90 or above is typical and does not by itself mean a duplicate.

## Band [0.90, 0.95): 15 pairs

| # | test id | pool id | cos | same label? | same vehicle | same session? | note |
|---|---|---|---|---|---|---|---|
| 1 | chrysler_town&country_2005\2005 chrysler town & country_00x0x_fWJkAbDixdo_600x450.jpg | toyota_highlander_2005\2005 Toyota Highlander_00c0c_9WVgkAmwFU9_600x450.jpg | 0.929 | no | no | no | both silver, straight rear view with plate blurred; different vehicles |
| 2 | jeep_wrangler_2007\2007 jeep wrangler_01515_NSMRYOkQgj_600x450.jpg | jeep_wrangler_2008\2008 Jeep Wrangler_00707_lzUVQS2QWhq_600x450.jpg | 0.908 | yes | no | no | both silver with black hardtop; 2-door vs 4-door Unlimited, different places |
| 3 | toyota_highlander_2002\2002 toyota highlander_00J0J_99awuwYY71Z_600x450.jpg | gmc_envoy_2007\2007 gmc envoy_00000_8WdGn9DhLeq_600x450.jpg | 0.907 | no | no | no | blue-gray vs gray SUV, gravel vs dirt lot |
| 4 | jeep_grand_cherokee_2000\jeep_grandcherokee_2000_37.jpg | jeep_grand_cherokee_2002\jeep_grandcherokee_2002_32.jpg | 0.938 | yes | no | no | same rear-3/4 pose on grass; gold vs silver, different wheels |
| 5 | dodge_grand caravan_1999\dodge_caravan_1999_36.jpg | chrysler_town&country_2008\chrysler_towncountry_2008_38.jpg | 0.910 | no | no | no | maroon vs light-blue minivan, straight rear view |
| 6 | nissan_xterra_2008\2008 nissan xterra_00b0b_6NkSJvqvzpR_600x450.jpg | nissan_xterra_2007\2007 nissan xterra_00x0x_45sN6nOV15Q_600x450.jpg | 0.921 | yes | no | no | white vs dark gray, different places |
| 7 | scion_tc_2010\scion_tc_2010_12.jpg | scion_tc_2007\scion_tc_2007_32.jpg | 0.908 | yes | no | no | black (red LED tails, date stamp) vs dark gray, different places |
| 8 | bmw_325i_2002\bmw_325i_2002_60.jpg | bmw_328i_1997\bmw_328i_1997_6.jpg | 0.942 | no | no | no | black E46 vs maroon E36, straight rear view with readable plates from different states |
| 9 | honda_accord_2005\2005 Honda Accord EX-L_00404_gjTBDNixLws_600x450.jpg | chrysler_sebring_2001\00w0w_fj9PEyurvkg_600x450.jpg | 0.903 | no | no | no | blue Accord vs red Sebring, same front-3/4 pose |
| 10 | honda_civic_2001\honda_civic_2001_17.jpg | chevrolet_malibu_2008\chevrolet_malibu_2008_4.jpg | 0.915 | no | no | no | gold vs silver sedan, same rear-3/4 phone shot on a street |
| 11 | toyota_tundra_2007\2007 toyota tundra_00p0p_fRgHTP9qVW8_600x450.jpg | toyota_tundra_2007\2007 toyota tundra_00l0l_6Wpw5sgXCnw_600x450.jpg | 0.933 | yes | **yes** | **yes** | same white double-cab TRD, same wheels and running boards, same concrete lot and tree line; front-3/4 vs rear-3/4 |
| 12 | cadillac_deville_1987\1987 Cadillac Coupe Deville_00Z0Z_jcZUDnFuRB3_600x450.jpg | cadillac_deville_1987\1987 Cadillac Coupe Deville_00404_kRURzHXWYJg_600x450.jpg | 0.922 | yes | **yes** | **yes** | same black coupe with white custom top in the same junkyard; side vs rear-3/4 |
| 13 | audi_a4_1998\00d0d_6dnKXj1Q7zc_600x450.jpg | pontiac_g6_2007\00808_2XlgRKI86mV_600x450.jpg | 0.905 | no | no | no | silver Audi vs blue-gray G6, both in parking lots |
| 14 | chevrolet_s10_1998\1998 chevrolet s10 blazer_00202_fETOoJVtbWr_600x450.jpg | chevrolet_s10_1998\1998 chevrolet s10 blazer_00a0a_grq82WvH8BV_600x450.jpg | 0.918 | yes | **yes** | **yes** | same red 2-door Blazer, same wheels, same lot with basketball hoops, same evening light; side vs front-3/4 |
| 15 | kia_sedona_2003\01515_1jUnEeS8m6j_600x450.jpg | kia_sedona_2003\2003 kia sedona_00G0G_b7LCgPCggJU_600x450.jpg | 0.930 | yes | no | no | test is darker green with an unpainted red mirror and a brick building; pool is lighter sage with body-color mirror in a wooded lot |

**Counts [0.90, 0.95):** same vehicle 3/15 (all 3 same session), different car 12/15, unsure 0. Same label 8/15.

## Band [0.85, 0.90): 10 pairs

| # | test id | pool id | cos | same label? | same vehicle | same session? | note |
|---|---|---|---|---|---|---|---|
| 1 | gmc_sierra_1500_2003\2003 GMC Sierra_00L0L_55mOYWY3P83_600x450.jpg | gmc_sierra_1500_2003\2003 GMC Sierra_00O0O_6ABSKr0DCbg_600x450.jpg | 0.859 | yes | **unsure, likely yes** | likely | black regular-cab Sierra with an orange beacon on the cab roof in both (confirmed on a zoomed crop), grass and trees, overcast, 320x240 in both; side view with cap vs front view, so I cannot confirm the cap or the plate |
| 2 | dodge_dakota_1997\dodge_dakota_1997_12.jpg | dodge_dakota_2000\dodge_dakota_2000_14.jpg | 0.897 | yes | no | no | both red with a front view; pool has black/two-tone lower trim and a garage behind, test has a chain fence |
| 3 | scion_tc_2007\scion_tc_2007_46.jpg | chrysler_sebring_2007\2007 chrysler sebring 4-door_00H0H_aOTb5bmxgQp_600x450.jpg | 0.863 | no | no | no (maybe the same kind of setting) | dark gray tC rear vs black Sebring front; both in Florida-style apartment lots with palms, hedges and a red car, but different vehicles |
| 4 | chevrolet_impala_1966\1966 Impala Station Wagon_00101_9BBWAE3S949_600x450.jpg | lincoln_towncar_1997\lincoln_towncar_1997_6.jpg | 0.862 | no | no | no | white '66 wagon vs cream Town Car, both rear views |
| 5 | acura_tl_2008\00l0l_bIZfW53A1NK_600x450.jpg | honda_civic_coupe_2004\00y0y_aQkZ4pxEJQK_600x450.jpg | 0.890 | no | no | no | bronze TL vs silver Civic coupe, same 3/4 pose |
| 6 | honda_odyssey_2003\honda_odyssey_2003_138.jpg | honda_odyssey_2002\honda_odyssey_2002_30.jpg | 0.886 | yes | no | no | blue vs champagne, straight rear view |
| 7 | cadillac_cts_2007\2007 cadillac cts_00W0W_cnl2CFUK7Nr_600x450.jpg | cadillac_cts_2007\2007 cadillac cts_00000_aRkTILfmTBW_600x450.jpg | 0.879 | yes | **unsure, likely yes** | likely | black CTS with the same polished multi-spoke wheels on a grass field with power lines; both portrait phone shots (~270x450); rear-3/4 vs front-3/4 with different backdrops (could be the same field from two directions) |
| 8 | nissan_altima_2005\nissan_altima_2005_326.jpg | nissan_altima_2005\nissan_altima_2005_240.jpg | 0.879 | yes | no | no | 3.5 SE with a spoiler on pavers vs 2.5 S on grass |
| 9 | cadillac_deville_2000\2000 Cadillac Deville Limo_00G0G_cpcPWsorI1M_600x450.jpg | lincoln_towncar_2000\2000 lincoln town car_00d0d_a0lwSRO6wgl_600x450.jpg | 0.888 | no | no | no | white DTS limo vs white Town Car with a damaged bumper |
| 10 | subaru_outback_2000\subaru_outbackwagon_2000_4.jpg | subaru_outback_2002\subaru_outbackwagon_2002_24.jpg | 0.890 | yes | no | no | maroon/silver vs green/silver two-tone, straight rear view |

**Counts [0.85, 0.90):** same vehicle 0 certain plus 2 likely (both likely same session), different car 8/10. Same label 6/10.

## Do shared filename titles predict the same vehicle?

In the sample, 5 pairs share folder and title (Tundra, Coupe Deville, S10 Blazer, Sierra, CTS). All 5 are the same vehicle: 3 certain and 2 likely. The other 20 pairs, which have a different title, a different folder, or no title, are all different cars. The Kia Sedona pair is in the same folder, but the test image has no title, and the cars are different.

Caveat: these are only 5 positives. The titles are generic (for example "2007 toyota tundra"), so two different sellers can share a title, especially for common models. Treat a shared title as a strong signal for a closer look, not as proof.

Whole-band rates of "same folder and same title" are 12.1% (540 images) in [0.90, 0.95) and 3.8% (141) in [0.85, 0.90). These rates are consistent with the visual hit rates of 3/15 and about 2/10. The sample is small, so the confidence intervals are wide: 3/15 gives roughly 4% to 48% (95%).

## Takeaways

1. Same-listing leakage still exists below the 0.95 cutoff. In [0.90, 0.95), 3 of 15 sampled test images (20%) have the same physical car from the same photo session in the pool, shot from a different angle. Different angles of one car are exactly what the cosine filter misses. Extrapolating is very uncertain, but the title proxy suggests something like 5% to 20% of the 4,474 images in this band (hundreds of images).
2. Most high-cosine pairs are not leakage. They match on pose and color across different makes and models: straight rear views, a 3/4 pose on grass, silver SUVs. CLIP cosine of 0.90 or above is the default for this dataset. Cosine alone cannot separate leakage from similar photos, and a stricter threshold would discard most of the test set.
3. The filename title within the same model+year folder looked like a good and cheap leakage flag here (5 of 5). Old-style `make_model_year_N.jpg` files have no listing metadata, so leakage there (none seen in this sample) cannot be flagged by filename. One option is to group the split by folder plus title, with the caveat about generic titles. Another is a pose-invariant same-instance check.
