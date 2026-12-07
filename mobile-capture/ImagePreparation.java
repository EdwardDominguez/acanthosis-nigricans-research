package org.acantosis.capture;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Matrix;
import android.media.ExifInterface;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;

final class ImagePreparation {
    static final int BYTE_LIMIT = 24 * 1024 * 1024;
    static final int INPUT_PIXELS = 16_000_000;
    final byte[] jpeg;
    final int width;
    final int height;
    final int outputWidth;
    final int outputHeight;
    final int orientation;

    private ImagePreparation(byte[] jpeg, int width, int height, int outputWidth, int outputHeight, int orientation) {
        this.jpeg = jpeg;
        this.width = width;
        this.height = height;
        this.outputWidth = outputWidth;
        this.outputHeight = outputHeight;
        this.orientation = orientation;
    }

    static ImagePreparation prepare(byte[] source, int minSide, int maxPixels) throws IOException {
        if (source.length > BYTE_LIMIT) throw new IllegalArgumentException("The JPEG exceeds 24 MiB.");
        BitmapFactory.Options bounds = new BitmapFactory.Options();
        bounds.inJustDecodeBounds = true;
        BitmapFactory.decodeByteArray(source, 0, source.length, bounds);
        int width = bounds.outWidth;
        int height = bounds.outHeight;
        if (!"image/jpeg".equals(bounds.outMimeType) || width < 1 || height < 1 || !hasJpegEnd(source)) {
            throw new IllegalArgumentException("Invalid image or unsupported format. Use a JPEG.");
        }
        if (Math.min(width, height) < minSide) {
            throw new IllegalArgumentException("Image is smaller than the configured minimum.");
        }
        long pixels = (long) width * height;
        if (pixels > INPUT_PIXELS) {
            throw new IllegalArgumentException("Image is too large. The input limit is 16 MP.");
        }
        ExifInterface exif = new ExifInterface(new ByteArrayInputStream(source));
        int orientation = exif.getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL);
        if (orientation < 1 || orientation > 8) orientation = ExifInterface.ORIENTATION_NORMAL;
        double ratio = Math.min(1, Math.sqrt((double) maxPixels / pixels));
        int targetWidth = (int) Math.floor(width * ratio);
        int targetHeight = (int) Math.floor(height * ratio);
        if (Math.min(targetWidth, targetHeight) < minSide) {
            throw new IllegalArgumentException("The image cannot meet both limits. Adjust the resolution.");
        }
        if (orientation == ExifInterface.ORIENTATION_NORMAL && ratio == 1) {
            return new ImagePreparation(source, width, height, width, height, orientation);
        }

        BitmapFactory.Options options = new BitmapFactory.Options();
        options.inScaled = false;
        options.inPreferredConfig = Bitmap.Config.ARGB_8888;
        options.inSampleSize = 1;
        while (width / (2 * options.inSampleSize) >= targetWidth
                && height / (2 * options.inSampleSize) >= targetHeight) {
            options.inSampleSize *= 2;
        }
        Bitmap decoded = BitmapFactory.decodeByteArray(source, 0, source.length, options);
        if (decoded == null) throw new IllegalArgumentException("Could not decode the JPEG.");
        Bitmap resized = decoded;
        Bitmap upright = decoded;
        try {
            resized = Bitmap.createScaledBitmap(decoded, targetWidth, targetHeight, true);
            upright = Bitmap.createBitmap(resized, 0, 0, targetWidth, targetHeight, orient(orientation), true);
            ByteArrayOutputStream output = new ByteArrayOutputStream();
            if (!upright.compress(Bitmap.CompressFormat.JPEG, 95, output)) {
                throw new IOException("JPEG encoding failed");
            }
            return new ImagePreparation(output.toByteArray(), width, height, upright.getWidth(),
                    upright.getHeight(), orientation);
        } finally {
            if (upright != resized && upright != decoded) upright.recycle();
            if (resized != decoded) resized.recycle();
            decoded.recycle();
        }
    }

    private static boolean hasJpegEnd(byte[] source) {
        for (int i = source.length - 1; i > 1; i--) {
            if ((source[i - 1] & 255) == 255 && (source[i] & 255) == 217) return true;
        }
        return false;
    }

    private static Matrix orient(int orientation) {
        Matrix matrix = new Matrix();
        switch (orientation) {
            case 2: matrix.setScale(-1, 1); break;
            case 3: matrix.setRotate(180); break;
            case 4: matrix.setScale(1, -1); break;
            case 5: matrix.setRotate(90); matrix.postScale(-1, 1); break;
            case 6: matrix.setRotate(90); break;
            case 7: matrix.setRotate(-90); matrix.postScale(-1, 1); break;
            case 8: matrix.setRotate(-90); break;
            default: break;
        }
        return matrix;
    }
}
