"""Actual surface angles, positive trailing edge up on either side."""


def surfaces(common, differential):
    """Return left and right in the same angular units as the inputs."""
    return common + differential, common - differential


def channels(left, right):
    """Return common and left-positive differential angles."""
    return (left + right) / 2, (left - right) / 2
