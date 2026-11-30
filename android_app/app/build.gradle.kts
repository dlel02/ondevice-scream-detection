plugins {
    id("com.android.application")
}

android {
    namespace = "edu.team2.acousticbench"
    compileSdk = 37
    buildToolsVersion = "36.0.0"

    defaultConfig {
        applicationId = "edu.team2.acousticbench"
        minSdk = 26
        targetSdk = 37
        versionCode = 1
        versionName = "1.0"
    }

    buildTypes {
        // 측정은 release(디버그 불가 · ART 최적화 적용)로 한다. 서명은 로컬 디버그 키.
        release {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    // .tflite 를 압축하지 않아야 MappedByteBuffer 로 메모리 매핑 로드가 가능하다.
    androidResources {
        noCompress += "tflite"
    }
}

dependencies {
    implementation("org.tensorflow:tensorflow-lite:2.17.0")
}
