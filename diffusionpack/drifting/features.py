def feature_groups(features, class_groups, samples_per_class):
    if features.ndim != 3 or features.shape[0] != class_groups * samples_per_class:
        raise ValueError("Features must be [classes*samples, locations, channels].")
    _, locations, channels = features.shape
    return features.reshape(class_groups, samples_per_class, locations, channels).permute(
        0, 2, 1, 3
    ).reshape(class_groups * locations, samples_per_class, channels)
