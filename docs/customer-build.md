# 制作同版的离线交付包

适用于已授权的构建维护者。使用独立的 Linux 构建目录、CPython 3.11 以上版本和完整装配树。客户使用说明在交付包的 README.md 中，运行时无需 Git、仓库或开发工具。预留空间给所有中间层和交付归档，建议至少 20 GiB 可用。

1. 在清洁的固定提交上通过源码、装配版和 CPU 检查。记录完整的 `git rev-parse HEAD`、`git rev-parse 'HEAD^{tree}'` 和运行清单摘要。不可将修改的工作区标记为原提交。
2. 依照 [复建](rebuild.md)、[镜像](../tools/README.md) 和 [现场套件](field.md) 的说明准备 STAGE、RELEASE、DOCKER、LAYER、DEMO_MODEL。RELEASE 含解出的 app 和 app.tgz，DOCKER 是相同装配树的 `tools/build_release.py --image` 新目录。LAYER 包含独立复建并核验的 ARM64 Python 依赖层。DEMO_MODEL 是已锁定的公开英语 Tiny.en CT2 案例，打包前需要有包含 Flite 的 ffmpeg。不要把客户模型、录音或标注用作内置示例。
3. 先生成缺少的输入。下面在与 `STAGE` 对应的干净 Git 检出根目录执行，承接[复建说明](rebuild.md)中的 `OUT`、`STAGE` 和 `OUT/builder`。准备好 `packaging`、包含 Flite 的 FFmpeg 和足够空间。事先阅读并确认 Tiny.en 的模型条款及转移许可。只有完整交付套件的显式演示选项会装入示例权重，SDK 制品不带权重。

```bash
set -eu
test -z "$(git status --porcelain)"
export COMMIT="$(git rev-parse HEAD)" TREE="$(git rev-parse 'HEAD^{tree}')"
export RELEASE="$OUT/native" DOCKER="$OUT/docker" LAYER="$OUT/arm-layer"
export WHEELS="$OUT/wheels" DEMO_MODEL="$OUT/tiny.en"
export RELEASE_ID="trial-$(git rev-parse --short=12 HEAD)" NEW_OUT="$OUT/delivery"
BUILD="$OUT/builder/bin/python"
python3.12 -IBS examples/checkpoint.py whisper --download "$DEMO_MODEL"
"$BUILD" -B "$STAGE/tools/build_release.py" --image --download --output "$DOCKER" \
  --cache "$OUT/cann" --wheels "$WHEELS"
"$BUILD" -B "$STAGE/deployment/image/dependencies.py" --wheels "$WHEELS" --output "$LAYER"
python3.12 -IBS "$DOCKER/verify_release.py" --deep
sha256sum "$DOCKER/SHA256SUMS"
```

已有完整的公开依赖缓存时，省去 `--download`，令 `--cache` 和 `--wheels` 指向已验证缓存。保存最后一行的摘要，在交付侧独立核对后把值传入 `DOCKER_PIN`。不要在不可信输入上现算现信。

4. 使用独立保管的 DOCKER/SHA256SUMS 摘要，按下列步骤构建。脚本检查容器配置和全部层、38 个 ARM64 依赖、应用与装配版本、演示权重和重建所用工具，逐项核对直装包和验收包，再读回两个 tar 中的每个文件。

```bash
umask 077
python -IBS "$STAGE/tools/build_customer.py" \
  --release "$RELEASE" --docker "$DOCKER" --docker-manifest-sha256 "$DOCKER_PIN" \
  --arm-layer "$LAYER" --demo-model "$DEMO_MODEL" --commit "$COMMIT" --tree "$TREE" \
  --release-id "$RELEASE_ID" --output "$NEW_OUT"
(cd "$NEW_OUT" && sha256sum --strict --check SHA256SUMS)
```

输出包含统一启动脚本 ascendvox.sh、DirectKit.tar、DockerKit.tar、独立验收包 AscendVox-validation.tar.gz、共用版本信息 RELEASE.json、分包清单摘要 KIT-PINS.json 和顶层 SHA256SUMS。分包中均包含自有 SHA256SUMS 与同一份 RELEASE.json。版本号由发布者提供，构建工具不签发或背书 Git 身份。获取包时应先从可信渠道核对归档摘要。解包后可使用 KIT-PINS.json 内对应的 inventory_sha256 作为 ASCENDVOX_RELEASE_SHA256，不能混用分包内容或摘要。

启动脚本在两个归档完成后生成，内含本版两个归档与各自清单的摘要。单独核对启动脚本的可信摘要后，将它与任选一个配套归档放在同一目录，运行 `bash ascendvox.sh help`。初次运行时校验和解包，此后从私有安装目录复用。

在已授权的目标环境用全新目录分别验证直装版和 Docker 版。应保留软硬件环境、验收清单、独立读回的结果及未覆盖项，参考 [在线验收](online-release.md) 和 [离线验收](acceptance.md)。随包分发的文档只涉及可用接口和可重复的验证方法。任何性能承诺、质量准入或业务部署都要经过相应实机、真实输入及负载条件的验证。
