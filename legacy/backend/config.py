from dataclasses import dataclass

@dataclass(frozen=True)
class Config:
    image_width: int = 200
    kernel_size: int = 3
    kernel_shape: str = "ellipse"
    close_iterations: int = 1
    open_iterations: int = 1
    # Opens OpenCV/PIL preview windows inside rotate_for_resistor. Must stay False for the
    # API server: cv2.waitKey(0) would block the request thread until a key is pressed.
    debug: bool = False

SEGMENTATION_CONFIG = Config()


@dataclass(frozen=True)
class BandReaderConfig:
    """Knobs for backend/band_reader.py. Tuned on the archive/ dev split with testing/evaluate_bands.py."""
    # --- refinement of the vision model's axis (backend/axis_refine.py) ---
    refine_axis: bool = True
    refine_pad_frac: float = 0.6       # search window = model box + this * its size on every side
    refine_work_width: int = 320
    refine_bg_median_frac: float = 0.8  # wide: in a window around the box the body is a big share
    refine_max_angle_deg: float = 25.0  # candidate must point roughly where the model's axis points
    refine_len_ratio: tuple[float, ...] = (0.3, 1.3)  # candidate length / model axis length
    # --- ribbon sampling along the axis ---
    ribbon_frac: float = 0.12          # half-width as a fraction of the axis length
    ribbon_min_px: int = 2
    ribbon_max_box_frac: float = 0.45  # half-width never exceeds this * min(box_w, box_h)
    end_margin_frac: float = 0.03      # trimmed off both ends (end caps, lead overshoot)
    min_columns: int = 24
    smooth_sigma_px: float = 1.0       # Gaussian smoothing along the axis (JPEG noise)
    # --- body and illumination ---
    env_window_frac: float = 0.25      # running-median window for the V envelope
    achromatic_sat: int = 60           # below this S the hue is noise
    body_tint_hue_deg: float = 25.0    # a segment within this hue of the body may be a tinted achromatic band
    achromatic_rel_lo: float = 0.5     # ... and counts as achromatic below this S / S_body ratio,
    achromatic_rel_hi: float = 0.8     # ... as chromatic above this one (linear in between)
    prior_min_sat: int = 70            # VLM prior compared only when both sides exceed this
    prior_hue_disagree_deg: float = 45.0
    # --- band / body separation ---
    hue_gate_sat: int = 120            # S at which hue is fully trusted: gate = min(S, S_body) / this
    band_hue_scale_deg: float = 45.0   # one "band's worth" of difference from the body, per feature
    band_sat_scale: float = 100.0
    band_val_scale: float = 0.35       # darker than the body
    band_val_scale_bright: float = 1.0   # brighter than the body (highlights on the body bulge)
    w_hue: float = 1.0                 # extra multipliers on the three bandness terms
    w_sat: float = 1.0
    w_val: float = 1.0
    split_step: float = 1.0            # colour step inside one run that splits touching bands
    split_min_width_ratio: float = 0.7 # both halves of a split must be at least this wide relative to each other
    hysteresis_ratio: float = 0.5      # a band seeded above the threshold extends while D > ratio * threshold
    min_band_frac: float = 0.03        # narrower runs are noise
    close_gap_frac: float = 0.006      # narrower gaps inside a run are bridged (glare dips)
    mad_k: float = 4.0                 # noise-floor threshold: median(D) + mad_k * MAD(D)
    body_noise_k: tuple[float, ...] = (2.0, 4.0)  # thresholds at body-noise median + k * MAD (weak bands)
    threshold_otsu_fractions: tuple[float, ...] = (0.5, 0.65, 0.8)
    threshold_percentiles: tuple[int, ...] = (60, 70, 80, 90)
    min_bands: int = 3
    max_bands: int = 6
    # candidate ranking = structure + w_decode * decode score + w_margin * classification margin
    sel_w_decode: float = 0.5
    sel_w_margin: float = 0.0
    sel_decode_fail_penalty: float = 1.0
    sel_body_count_prior: float = 0.5  # bonus for 5 bands on a blue body / 4 on a tan one
    sel_w_unexplained: float = 1.0     # penalty for bandness mass above the body noise left outside every band
    unexplained_noise_k: float = 3.0   # body noise level = median + k * MAD of the body bandness
    body_like_hue_deg: float = 15.0
    body_like_sat: int = 25
    body_like_val_rel: float = 0.2     # a body-like segment is at most this much darker ...
    body_like_val_rel_bright: float = 0.2  # ... or this much brighter than the body
    # --- classification ---
    hue_scale_deg: float = 90.0        # hue difference that counts as "completely different"
    sheen_threshold: float = 0.08      # std of V_rel inside a segment that reads as metallic
    sheen_bonus: float = 0.03
    tolerance_bonus: float = 0.08      # for gold/silver/brown/red in the tolerance position
    multiplier_penalty: float = 0.1    # gray/white as a multiplier (x1e8, x1e9) practically never occurs
    digit_metallic_penalty: float = 0.2  # gold/silver can never be a digit
    tolerance_gap_max_ratio: float = 2.5 # a tolerance gap wider than this many pitches hints at a missed band
    tolerance_gap_penalty: float = 0.25
    value_min_ohms: float = 0.05       # decoded values outside this range are implausible
    value_max_ohms: float = 1e8
    margin_ref: float = 0.15           # bootstrap prototypes: margin that counts as fully confident
    # --- data-fitted colour model (backend/band_colour_model.json), scores in NLL units ---
    z_cap: float = 4.0                 # per-feature z-score cap (robustness to one wild feature)
    margin_ref_nll: float = 3.0        # NLL gap to the runner-up that counts as fully confident
    nll_tolerance_bonus: float = 2.0   # gold/silver/brown/red in the tolerance position
    nll_multiplier_penalty: float = 2.0  # gray/white as multiplier
    nll_digit_metallic_penalty: float = 0.0  # gold/silver as a digit - 0: decode_bands already forbids it, a soft penalty only recolours the band (measured on dev)
    # --- output ---
    low_conf_threshold: float = 0.5    # = weakest band margin below half of margin_ref_nll
    conf_nonstandard_factor: float = 0.8   # value not in E24 / E96
    conf_out_of_range_factor: float = 0.5  # value outside value_min_ohms..value_max_ohms
    conf_prior_disagree_factor: float = 0.8  # body colour disagrees with the vision model
    conf_reversed_factor: float = 0.85     # read against the direction the vision model gave
    debug_dir: str = "testing/out"     # PNG dumps when SEGMENTATION_CONFIG.debug is on


BAND_READER_CONFIG = BandReaderConfig()