// China mirrors help local builds; on CI (GitHub-hosted runners) use official sources.
val isCI = System.getenv("CI") == "true"

fun rewriteChinaMirrors(repos: org.gradle.api.artifacts.dsl.RepositoryHandler) {
    if (isCI) return
    repos.all {
        if (this is org.gradle.api.artifacts.repositories.MavenArtifactRepository) {
            val u = url.toString()
            when {
                u.contains("dl.google.com/dl/android/maven2") ->
                    setUrl("https://maven.aliyun.com/repository/google")
                u.contains("repo.maven.apache.org/maven2") || u.contains("repo1.maven.org/maven2") ->
                    setUrl("https://maven.aliyun.com/repository/public")
                u.contains("plugins.gradle.org/m2") ->
                    setUrl("https://maven.aliyun.com/repository/gradle-plugin")
                u.contains("storage.googleapis.com/download.flutter.io") ->
                    setUrl("https://storage.flutter-io.cn/download.flutter.io")
            }
        }
    }
}

allprojects {
    repositories {
        if (isCI) {
            google()
            mavenCentral()
            maven { url = uri("https://storage.googleapis.com/download.flutter.io") }
        } else {
            maven { url = uri("https://maven.aliyun.com/repository/google") }
            maven { url = uri("https://maven.aliyun.com/repository/public") }
            maven { url = uri("https://mirrors.cloud.tencent.com/nexus/repository/maven-public/") }
            maven { url = uri("https://storage.flutter-io.cn/download.flutter.io") }
        }
    }
    rewriteChinaMirrors(repositories)
    buildscript {
        rewriteChinaMirrors(repositories)
    }
}

val newBuildDir: Directory =
    rootProject.layout.buildDirectory
        .dir("../../build")
        .get()
rootProject.layout.buildDirectory.value(newBuildDir)

subprojects {
    val newSubprojectBuildDir: Directory = newBuildDir.dir(project.name)
    project.layout.buildDirectory.value(newSubprojectBuildDir)
    afterEvaluate {
        if (plugins.hasPlugin("com.android.library")) {
            extensions.findByType(com.android.build.gradle.LibraryExtension::class.java)?.apply {
                compileSdk = 36
            }
        }
    }
}
subprojects {
    project.evaluationDependsOn(":app")
}

tasks.register<Delete>("clean") {
    delete(rootProject.layout.buildDirectory)
}
