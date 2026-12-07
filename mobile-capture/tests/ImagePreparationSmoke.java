package org.acantosis.capture;

import java.util.Arrays;

public final class ImagePreparationSmoke {
    public static void main(String[] args) throws Exception {
        byte[] input = MainActivity.syntheticJpeg();
        ImagePreparation same = ImagePreparation.prepare(input, 224, 8_000_000);
        require(Arrays.equals(input, same.jpeg), "Eligible JPEG reaches Android v2 unchanged");
        require(same.width == 352 && same.height == 288, "Input dimensions");
        require(same.outputWidth == 352 && same.outputHeight == 288, "Output dimensions without resizing");

        checkFailure(Arrays.copyOf(input, input.length - 16), 224, "Invalid image");
        checkFailure(input, 300, "Image is smaller");
        String tie = MainActivity.formatScores(new float[]{2.611059f, -6.148623f, 2.611059f, -1.179188f});
        require(tie.contains("Tie for highest score: Acanthosis nigricans / Healthy skin"), "Exact tie");
        String near = MainActivity.formatScores(new float[]{2.611059f, -6.148623f, 2.611063f, -1.179188f});
        require(near.contains("Highest score: Healthy skin"), "Difference hidden by rounding");
    }

    private static void checkFailure(byte[] image, int min, String expected) throws Exception {
        try {
            ImagePreparation.prepare(image, min, 8_000_000);
        } catch (IllegalArgumentException error) {
            require(error.getMessage().contains(expected), expected);
            return;
        }
        throw new AssertionError("Expected " + expected);
    }

    private static void require(boolean result, String name) {
        if (!result) throw new AssertionError(name);
        System.out.println("PASS " + name);
    }
}
