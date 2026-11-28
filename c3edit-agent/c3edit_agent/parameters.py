"""Explicit fixed method parameters, validated to prevent accidental drift."""

ALGORITHM = {
    'comparison_gap': 0.5,
    'targeted_top_candidates': 3,
    'refocus_max_priority_edits': 4,
    'progressive_retry_budget': 2,
    'repair_attempts': 2,
    'preservation_phrase_limit': 4,
    'global_mask_max_fraction': 0.9,
    'repair_mask_max_fraction': 0.4,
    'sam_box_min_fraction': 0.35,
    'box_padding_fraction': 0.15,
    'box_min_padding_short_ratio': 0.01,
    'anchor_dilation_short_ratio': 0.02,
    'attribute_dilation_short_ratio': 0.01,
    'geometry_dilation_short_ratio': 0.02,
    'repair_dilation_short_ratio': 0.01,
    'repair_support_dilation_short_ratio': 0.01,
    'feather_sigma_short_ratio': 0.005,
    'feather_core_short_ratio': 0.005,
    'change_blur_short_ratio': 0.003,
    'noise_min_outside_fraction': 0.05,
    'noise_percentile': 95,
    'change_threshold_min': 10.0,
    'noise_multiplier': 1.5,
    'change_open_short_ratio': 0.002,
    'change_close_short_ratio': 0.005,
    'change_min_component_fraction': 0.0002,
    'tone_radius_min': 2,
    'tone_radius_short_ratio': 0.015,
    'tone_epsilon': 0.001,
    'tone_delta': 0.01,
    'alignment_aspect_tolerance': 0.1,
    'dimension_multiple': 16,
    'planner_coverage_min': 0.85,
    'planner_edit_count_max': 12,
    'progressive_step_count_max': 3,
    'preservation_question_count_min': 3,
    'preservation_question_count_max': 10,
    'preservation_questions_per_edit_max': 3,
    'early_question_count_min': 3,
    'early_question_count_max': 8,
    'explicit_keep_count_max': 6,
    'registration': {
        'sift_features': 2500,
        'ratio_test': 0.7,
        'ransac_threshold': 1.5,
        'ransac_iterations': 3000,
        'ransac_confidence': 0.99,
        'refine_iterations': 10,
        'minimum_inliers': 50,
        'maximum_rmse': 1.5,
        'maximum_scale_delta': 0.02,
        'maximum_rotation_degrees': 0.5,
        'maximum_shear': 0.01,
        'ecc_iterations': 100,
        'ecc_epsilon': 1e-06,
        'ecc_gaussian_size': 5
    }
}


def validate(config):
    if config.get('algorithm') != ALGORITHM:
        raise ValueError(
            (
                'Algorithm parameters differ from the fixed method; use the '
                'supplied complete configuration'
            )
        )
