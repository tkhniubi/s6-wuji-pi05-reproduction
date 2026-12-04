# RealSense D405 本地 CAD

官方来源：<https://dev.realsenseai.com/docs/cad-files/>  
下载入口：<https://dev.realsenseai.com/download/41950/>

本地应存在但不提交 Git：

```text
D405_Solid.SLDPRT
```

预期 SHA-256：

```text
745aaeaf2d2396726631c57a9cccb4a67f29d5b77f2e15bd47dde23117389d76
```

用途：机械包络、安装孔/连接器空间检查和 Isaac CAD 转换。重新分发条款尚未审查，因此默认 local-only。

从已下载的官方 D400 CAD ZIP 可重复归档：

```bash
cd /home/dm/Project/chopsticks
scripts/assets/vendor_upstream_assets.sh \
  --wuji-repo /path/to/wuji-description \
  --realsense-archive /path/to/realsense-d400-cad.zip
```

脚本会先核对 ZIP 字节数、ZIP SHA-256、CRC、成员唯一性和成员
SHA-256，再写入本目录；任何一项不匹配都会在复制前停止。由于上游下载响应可能使用非 `.zip` 文件名，应以内容、lock 和哈希为准，不以扩展名判断。
