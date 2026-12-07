package org.acantosis.demo;

import java.io.ByteArrayInputStream;
import java.io.File;
import java.io.FileNotFoundException;
import java.util.zip.ZipFile;

public final class AndroidSmoke {
    public static void main(String[] args) throws Exception {
        System.setProperty("onnxruntime.native.path", args[0]);
        byte[] jpeg = MainActivity.syntheticJpeg();
        try (ZipFile apk = new ZipFile(args[1])) {
            for (String model : new String[]{"mixed.onnx", "reference.ort"}) {
                String outcome = MainActivity.analyzeJpeg(jpeg, model, model.endsWith(".ort"), true,
                        () -> apk.getInputStream(apk.getEntry("assets/" + model)));
                for (String label : new String[]{"Acanthosis nigricans", "Confluent and reticulated papillomatosis",
                        "Healthy skin", "Terra firma-forme dermatosis (TFFD)"}) {
                    if (!outcome.matches("(?s).*" + java.util.regex.Pattern.quote(label)
                            + "  -?[0-9]+[.,][0-9]{3}\\R.*")) {
                        throw new AssertionError("Missing score in " + model + "\n" + outcome);
                    }
                }
                require("Warning " + model, outcome, "They are not probabilities");
                System.out.println(outcome);
            }
        }
        require("Invalid bytes", MainActivity.analyzeJpeg(new byte[]{1,2,3}, "", false, false,
                () -> { throw new AssertionError("Invalid input opened the model"); }), "Invalid image");
        require("Undersized JPEG", MainActivity.analyzeJpeg(MainActivity.syntheticJpeg(96, 96), "", false, true,
                () -> { throw new AssertionError("Undersized JPEG opened the model"); }), "Invalid image");
        require("Missing model", MainActivity.analyzeJpeg(jpeg, "", false, true,
                () -> { throw new FileNotFoundException(); }), "Model unavailable");
        require("Execution error", MainActivity.analyzeJpeg(jpeg, "", false, true,
                () -> new ByteArrayInputStream(new byte[]{1,2,3})), "On-device model execution failed");
        if (args.length > 2) {
            try (java.io.FileOutputStream output = new java.io.FileOutputStream(new File(args[2]))) {
                output.write(jpeg);
            }
        }
    }

    private static void require(String name, String outcome, String expected) {
        if (!outcome.contains(expected)) throw new AssertionError(name + ": " + outcome);
        System.out.println("PASS " + name);
    }
}
