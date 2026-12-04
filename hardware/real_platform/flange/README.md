# 带定位销的 UR10e → ATI Mini45 转接法兰

源文件为用户提供的 `UR_10.stl`，保留原始毫米坐标与文件字节；材料由用户确认是 **PLA 打印**。此法兰是当前real场景上方转接件。

![装配近景](assembly.png)

## 孔位和轴向

![三个接口孔位核对](alignment.png)

- UR 贴合面：STL z=−15 mm。UR 端定位销中心 `(0, −25)` mm，对应 UR **−Y**；4个安装孔位于直径50 mm的分布圆、45°+90°间隔。
- ATI 贴合面：STL z=48 mm；两安装面相距 **63 mm**。ATI 端销中心约 `(+19.62, 0)` mm，对应 ATI **+X**；6个安装孔位于直径39.24 mm的分布圆。
- STL 转为米后沿工具 +Z 平移15 mm，使UR贴合面落在tool0的z=0。不能把STL最低点−19 mm当作贴合面：最下方4 mm是销和定位凸台。
- 用户所说的 UR 轴以物理工具输出面/tool0 为基准；ROS里名为 `flange` 的辅助帧方向不同，不能仅按名称套用。
- ATI 的 +X/+Y 与这个新法兰的 +X/+Y 对齐；**ATI +Y 是朝桌面前方的基准**。
- 当前刀架保持相对 ATI 的 **+90°** 安装角，其6个螺孔匹配Mini45工具侧的直径28.2 mm孔圆。此时当前刀尖长度方向为 **ATI −X**。当前刀架的孔位和安装方向按实物建模。

参考：[UR10e机械接口手册](https://s3-eu-west-1.amazonaws.com/ur-support-site/216442/711-039-00_UR10e_User_Manual_en_Global.pdf)、[ATI Mini45-E 图纸9230-05-1315](https://www.ati-ia.com/app_content/Documents/9230-05-1315.auto.pdf)。位置数值来自STL截面拟合，与图纸的名义孔圆及方向对照，详见 [alignment.json](alignment.json)。接收端使用现有几何包络，并未取得带所有孔的实物CAD；这里验证的是孔中心、安装面和轴向，不是螺纹、加工公差、螺栓长度或实际装配认证。

## 当前装配与检查

法兰网格由本目录的 `UR_10.stl` 生成。PLA实心密度估算1240 kg/m³、体积约91.55 cm³、质量约113.5 g；实际打印填充率和称重尚未测量。感知原点距ATI安装面3.5 mm、距工具面12.2 mm。当前装配的质量、惯量、位置和轴向见 `alignment.json`。

```bash
python hardware/real_platform/flange/install_flange.py
python hardware/real_platform/verify_scene.py
python -m pytest tests/test_real_flange_asset.py -q
python hardware/real_platform/flange/refresh_render.py
python hardware/real_platform/flange/plot_alignment.py
```

渲染刷新直接使用当前场景FK和机器人局部网格，不依赖历史版本。完整场景与渲染入口见[平台说明](../README.md)。真机TCP、负载、重心及传感器坐标需要实际标定。
