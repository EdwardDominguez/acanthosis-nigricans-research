import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import java.io.*;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.*;
import java.util.zip.*;

public class AnMobileValidation {
    private static final int SIDE = 224;
    private static final int BITS = 22;
    private static final float[] MEAN = {.485f, .456f, .406f};
    private static final float[] STD = {.229f, .224f, .225f};

    private static byte[] rgb(Bitmap bitmap) {
        int w = bitmap.getWidth(), h = bitmap.getHeight();
        int[] argb = new int[w * h];
        bitmap.getPixels(argb, 0, w, 0, 0, w, h);
        byte[] result = new byte[3 * argb.length];
        for (int i = 0; i < argb.length; i++) {
            for (int c = 0; c < 3; c++) result[3 * i + c] = (byte)(argb[i] >> (16 - 8 * c));
        }
        return result;
    }

    private static Bitmap decode(byte[] jpeg) {
        BitmapFactory.Options options = new BitmapFactory.Options();
        options.inScaled = false;
        options.inPreferredConfig = Bitmap.Config.ARGB_8888;
        Bitmap bitmap = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.length, options);
        if (bitmap == null) throw new IllegalArgumentException("Invalid JPEG");
        return bitmap;
    }

    private static final class Kernel {
        final int start;
        final int[] weights;
        Kernel(int input, int output, int index) {
            double scale = (double)input / output;
            double support = Math.max(1.0, scale);
            double center = (index + .5) * scale;
            start = Math.max(0, (int)(center - support + .5));
            int end = Math.min(input, (int)(center + support + .5));
            double[] values = new double[end - start];
            double sum = 0;
            for (int i = 0; i < values.length; i++) {
                values[i] = Math.max(0, 1 - Math.abs((start + i - center + .5) * (1.0 / support)));
                sum += values[i];
            }
            weights = new int[values.length];
            for (int i = 0; i < values.length; i++) weights[i] = (int)(.5 + values[i] / sum * (1 << BITS));
        }
    }

    private static byte[] resample(byte[] input, int width, int height, boolean horizontal) {
        int source = horizontal ? width : height;
        if (source == SIDE) return input;
        int outWidth = horizontal ? SIDE : width;
        int outHeight = horizontal ? height : SIDE;
        byte[] result = new byte[3 * outWidth * outHeight];
        Kernel[] kernels = new Kernel[SIDE];
        for (int i = 0; i < SIDE; i++) kernels[i] = new Kernel(source, SIDE, i);
        for (int y = 0; y < outHeight; y++) {
            for (int x = 0; x < outWidth; x++) {
                Kernel k = kernels[horizontal ? x : y];
                int base = horizontal ? y * width + k.start : k.start * width + x;
                int stride = horizontal ? 1 : width;
                for (int c = 0; c < 3; c++) {
                    int value = 1 << (BITS - 1);
                    for (int i = 0; i < k.weights.length; i++) {
                        value += (input[3 * (base + i * stride) + c] & 255) * k.weights[i];
                    }
                    result[3 * (y * outWidth + x) + c] = (byte)Math.max(0, Math.min(255, value >> BITS));
                }
            }
        }
        return result;
    }

    private static byte[] resize(byte[] pixels, int width, int height) {
        // Pillow 13 downsamples vertically first for disproportionately tall inputs.
        if (height > SIDE && height - SIDE > 2 * (width - SIDE)) {
            return resample(resample(pixels, width, height, false), width, SIDE, true);
        }
        return resample(resample(pixels, width, height, true), SIDE, height, false);
    }

    private static float[] tensor(byte[] rgb) {
        int plane = SIDE * SIDE;
        float[] values = new float[3 * plane];
        for (int c = 0; c < 3; c++) {
            for (int i = 0; i < plane; i++) values[c * plane + i] = ((rgb[3*i+c] & 255) / 255f - MEAN[c]) / STD[c];
        }
        return values;
    }

    private static float[] preprocess(byte[] jpeg) {
        Bitmap bitmap = decode(jpeg);
        try {
            return tensor(resize(rgb(bitmap), bitmap.getWidth(), bitmap.getHeight()));
        } finally { bitmap.recycle(); }
    }

    private static float[] infer(OrtEnvironment env, OrtSession session, float[] input) throws Exception {
        try (OnnxTensor value = OnnxTensor.createTensor(env, FloatBuffer.wrap(input), new long[]{1,3,SIDE,SIDE});
             OrtSession.Result result = session.run(Collections.singletonMap("image", value))) {
            return ((float[][])result.get(0).getValue())[0];
        }
    }

    private static int argmax(float[] logits) {
        int best = 0;
        for (int i = 1; i < logits.length; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }

    private static long memory(String key) throws IOException {
        try (BufferedReader stream = new BufferedReader(new FileReader("/proc/self/status"))) {
            for (String line; (line = stream.readLine()) != null;) {
                if (line.startsWith(key + ":")) return Long.parseLong(line.trim().split("\\s+")[1]);
            }
        }
        throw new IOException("Missing " + key);
    }

    private static double elapsed(long start) { return (System.nanoTime() - start) / 1e6; }

    private static void put(ZipOutputStream zip, String name, byte[] value) throws IOException {
        zip.putNextEntry(new ZipEntry(name));
        zip.write(value);
        zip.closeEntry();
    }

    private static void audit(ZipFile source, String output, List<String> names) throws Exception {
        try (ZipOutputStream zip = new ZipOutputStream(new FileOutputStream(output))) {
            for (String name : names) {
                byte[] bytes = source.getInputStream(source.getEntry(name)).readAllBytes();
                Bitmap bitmap = decode(bytes);
                int width = bitmap.getWidth(), height = bitmap.getHeight();
                byte[] decoded = rgb(bitmap);
                Bitmap before = Bitmap.createScaledBitmap(bitmap, SIDE, SIDE, true);
                put(zip, name + ".bitmap", rgb(before));
                if (before != bitmap) before.recycle();
                bitmap.recycle();
                byte[] scaled = resize(decoded, width, height);
                put(zip, name + ".resized", scaled);
                java.nio.ByteBuffer tensorBytes = java.nio.ByteBuffer.allocate(12 * SIDE * SIDE).order(java.nio.ByteOrder.LITTLE_ENDIAN);
                tensorBytes.asFloatBuffer().put(tensor(scaled));
                put(zip, name + ".tensor.sha256", java.security.MessageDigest.getInstance("SHA-256").digest(tensorBytes.array()));
                put(zip, name + ".decoded.sha256", java.security.MessageDigest.getInstance("SHA-256").digest(decoded));
                if (name.equals(names.get(0)) || name.equals(names.get(names.size()-1))) {
                    put(zip, name + ".decoded", decoded);
                    put(zip, name + ".tensor", tensorBytes.array());
                }
                System.out.printf("dimensions,%s,%d,%d%n", name, width, height);
            }
        }
    }

    public static void main(String[] args) throws Exception {
        Locale.setDefault(Locale.ROOT);
        try (ZipFile source = new ZipFile(args[2])) {
            List<String> names = new ArrayList<>();
            source.stream().forEach(entry -> names.add(entry.getName()));
            if (args[0].equals("audit")) {
                audit(source, args[3], names);
                return;
            }
            System.setProperty("onnxruntime.native.path", args[0]);
            OrtEnvironment env = OrtEnvironment.getEnvironment();
            try (OrtSession.SessionOptions opts = new OrtSession.SessionOptions()) {
                opts.setIntraOpNumThreads(2);
                opts.setInterOpNumThreads(1);
                long idle = memory("VmRSS");
                long start = System.nanoTime();
                try (OrtSession session = env.createSession(args[1], opts)) {
                    System.out.printf("initialization,%.6f,%d%n", elapsed(start), idle);
                    if (args[3].equals("validation")) {
                        for (String name : names) {
                            byte[] jpeg = source.getInputStream(source.getEntry(name)).readAllBytes();
                            float[] result = infer(env, session, preprocess(jpeg));
                            System.out.printf("prediction,%s,%d,%.9g,%.9g,%.9g,%.9g%n",name,argmax(result),
                                              result[0],result[1],result[2],result[3]);
                        }
                    } else {
                        byte[] cold = source.getInputStream(source.getEntry(names.get(0))).readAllBytes();
                        start = System.nanoTime();
                        argmax(infer(env, session, preprocess(cold)));
                        System.out.printf("cold,%.6f%n", elapsed(start));
                        for (int i = -30; i < 200; i++) {
                            String name = names.get(i < 0 ? i + 30 : i);
                            byte[] jpeg = source.getInputStream(source.getEntry(name)).readAllBytes();
                            start = System.nanoTime();
                            int pred = argmax(infer(env, session, preprocess(jpeg)));
                            double full = elapsed(start);
                            float[] input = preprocess(jpeg);
                            start = System.nanoTime();
                            argmax(infer(env, session, input));
                            double pure = elapsed(start);
                            if (i >= 0) System.out.printf("sample,%s,%.6f,%.6f,%d%n",name,full,pure,pred);
                        }
                    }
                    System.out.printf("memory,%d,%d%n",idle,memory("VmHWM"));
                }
            }
        }
    }
}



