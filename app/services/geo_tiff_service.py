
import json
from pathlib import Path

import cv2
import numpy as np
import rasterio

from rasterio.features import shapes
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import transform_geom

from app.utils.disk import atomic_write_text, check_disk_space

def read_image(path):
    """支持中文路径的图像读取。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)

    if image is None:
        raise ValueError(f"无法读取图像: {path}")

    return image

def save_image(path, image):
    """支持中文路径的图像保存。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    suffix = path.suffix.lower()

    ok, buffer = cv2.imencode(suffix, image)

    if not ok:
        raise RuntimeError(f"图像编码失败: {path}")

    check_disk_space(path, int(buffer.size), action="保存地理图像")
    buffer.tofile(str(path))

def stretch_to_uint8(image, valid_mask=None):
    """
    将多波段影像转换为 uint8。

    image: H × W × C
    """

    result = np.zeros(
        image.shape,
        dtype=np.uint8
    )

    for i in range(image.shape[2]):

        band = image[:, :, i].astype(np.float32)

        valid = np.isfinite(band)

        if valid_mask is not None:
            valid &= valid_mask

        if not np.any(valid):
            continue

        # 只拷贝有效像素一次，允许 percentile 原地分区，减少全图级临时数组
        valid_values = band[valid]
        p2, p98 = np.percentile(
            valid_values,
            [2, 98],
            overwrite_input=True
        )
        del valid_values

        if p98 <= p2:
            continue

        # 原地归一化，避免重复分配整幅 float32 临时数组
        band -= p2
        band /= (p98 - p2)
        np.clip(band, 0, 1, out=band)
        band *= 255

        result[:, :, i] = band.astype(np.uint8)

    return result

# ==================================================
# 第一步：GeoTIFF 转普通图像
# ==================================================

def tiff_to_image(
    tif_path,
    output_dir,
    bands=(1, 2, 3),
    max_size=None,
    image_format="png"
):
    """
    将 GeoTIFF 转换成 SAM 可用的 RGB 图像。

    参数
    ----
    tif_path:
        原始 GeoTIFF 路径。

    output_dir:
        输出目录。

    bands:
        RGB 波段顺序，例如 (1, 2, 3)。

    max_size:
        最大图像边长。
        None 表示保持原始分辨率。

    image_format:
        png 或 jpg。

    返回
    ----
    image_path:
        转换后的普通图像。

    metadata_path:
        地理映射元数据文件。
    """

    tif_path = Path(tif_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    image_format = image_format.lower().lstrip(".")

    if image_format not in ("png", "jpg", "jpeg"):
        raise ValueError("仅支持 PNG 或 JPG")

    if len(bands) != 3:
        raise ValueError("必须选择三个 RGB 波段")

    if max_size is not None and max_size <= 0:
        raise ValueError("max_size 必须大于 0")

    with rasterio.open(tif_path) as src:

        if src.crs is None:
            raise ValueError(
                "原始 TIFF 缺少 CRS，无法进行地理坐标映射"
            )

        if not all(
            1 <= band <= src.count
            for band in bands
        ):
            raise ValueError(
                f"波段超出范围，影像只有 {src.count} 个波段"
            )

        original_width = src.width
        original_height = src.height

        # 计算输出尺寸
        if max_size is None:
            output_width = original_width
            output_height = original_height

        else:
            scale = min(
                1.0,
                max_size / max(
                    original_width,
                    original_height
                )
            )

            output_width = max(
                1,
                round(original_width * scale)
            )

            output_height = max(
                1,
                round(original_height * scale)
            )

        # 读取 RGB 波段
        # Rasterio 输出 C × H × W
        image = src.read(
            indexes=list(bands),
            out_shape=(
                3,
                output_height,
                output_width
            ),
            resampling=Resampling.bilinear,
            masked=True
        )

        # 获取有效像素
        valid_mask = ~np.any(
            np.ma.getmaskarray(image),
            axis=0
        )

        # 转换为 H × W × C
        image = np.moveaxis(
            image.filled(0),
            0,
            -1
        )

        # 转换为 uint8
        rgb = stretch_to_uint8(
            image,
            valid_mask=valid_mask
        )

        # 无效区域设为黑色
        rgb[~valid_mask] = 0

        # OpenCV 保存时需要 RGB → BGR
        bgr = cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2BGR
        )

        image_path = output_dir / (
            f"{tif_path.stem}_sam.{image_format}"
        )

        save_image(
            image_path,
            bgr
        )

        # 原始 GeoTIFF 的地理变换矩阵
        original_transform = src.transform

        # 输出图像的地理变换矩阵
        # 处理 TIFF → PNG 时发生的尺寸变化
        output_transform = (
            original_transform
            * Affine.scale(
                original_width / output_width,
                original_height / output_height
            )
        )

        # 保存映射元数据
        metadata = {
            "version": 1,

            "source_tif": str(
                tif_path.resolve()
            ),

            "image_path": str(
                image_path.resolve()
            ),

            "original_width": original_width,
            "original_height": original_height,

            "output_width": output_width,
            "output_height": output_height,

            "crs": src.crs.to_wkt(),

            "original_transform": list(
                original_transform
            )[:6],

            "output_transform": list(
                output_transform
            )[:6],

            "bands": list(bands),

            "image_format": image_format
        }

    metadata_path = output_dir / (
        f"{tif_path.stem}_sam.geo.json"
    )

    atomic_write_text(
        metadata_path,
        json.dumps(metadata, ensure_ascii=False, indent=2),
        action="写入地理映射元数据",
    )

    return {
        "image_path": str(image_path),
        "metadata_path": str(metadata_path),
        "metadata": metadata
    }

# ==================================================
# 第二步：SAM Mask → 地理坐标
# ==================================================

def mask_to_geo(
    mask_path,
    metadata_path,
    output_dir,
    threshold=127,
    foreground_value=255,
    export_geojson=True,
    restore_original_size=False
):
    """
    将 SAM 输出的 Mask 映射回地理坐标。

    约定：
    1. Mask 与第一步输出的图像像素对齐。
    2. Mask 为单通道二值图像。
    3. foreground_value 指定目标像素值。

    如果 restore_original_size=True，
    则将 Mask 最近邻重采样回原始 TIFF 尺寸。
    """

    mask_path = Path(mask_path)
    metadata_path = Path(metadata_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 读取地理映射元数据
    with open(
        metadata_path,
        "r",
        encoding="utf-8"
    ) as f:

        metadata = json.load(f)

    if metadata.get("version") != 1:
        raise ValueError("不支持的地理映射文件版本")

    # 读取 SAM Mask
    mask_image = read_image(mask_path)

    # 当前版本只接受单通道 Mask
    # 避免将彩色叠加预览误认为真实分割结果
    if mask_image.ndim != 2:
        raise ValueError(
            "SAM Mask 必须是单通道图像，"
            "不能使用 RGB 分割叠加预览图"
        )

    expected_width = metadata["output_width"]
    expected_height = metadata["output_height"]

    actual_height, actual_width = mask_image.shape

    # 严格检查 Mask 尺寸
    # 防止错误缩放导致地理位置不准确
    if (
        actual_width != expected_width
        or actual_height != expected_height
    ):
        raise ValueError(
            "SAM Mask 尺寸与转换后的图像不一致。\n"
            f"预期: {expected_width} × {expected_height}\n"
            f"实际: {actual_width} × {actual_height}\n"
            "请确保 SAM 输出的 Mask 已恢复到输入图像尺寸。"
        )

    # 转换为二值 Mask
    # 兼容目标为 1 或 255 的情况
    if foreground_value == 1:
        binary_mask = (
            mask_image == 1
        ).astype(np.uint8)

    elif foreground_value == 255:
        binary_mask = (
            mask_image > threshold
        ).astype(np.uint8)

    else:
        binary_mask = (
            mask_image == foreground_value
        ).astype(np.uint8)

    # 读取输出图像的地理变换矩阵
    transform = Affine(
        *metadata["output_transform"]
    )

    crs = rasterio.crs.CRS.from_wkt(
        metadata["crs"]
    )

    # 可选：恢复到原始 TIFF 尺寸
    if restore_original_size:

        original_width = metadata["original_width"]
        original_height = metadata["original_height"]

        binary_mask = cv2.resize(
            binary_mask,
            (
                original_width,
                original_height
            ),
            interpolation=cv2.INTER_NEAREST
        )

        transform = Affine(
            *metadata["original_transform"]
        )

    height, width = binary_mask.shape

    # ----------------------------------------------
    # 输出带地理参考的 GeoTIFF
    # ----------------------------------------------

    geotiff_path = output_dir / (
        f"{mask_path.stem}_geo.tif"
    )

    # 磁盘保护：LZW 压缩后的 GeoTIFF 不会超过未压缩单波段大小
    check_disk_space(geotiff_path, width * height, action="写入地理参考 GeoTIFF")

    with rasterio.open(
        geotiff_path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="uint8",
        crs=crs,
        transform=transform,
        nodata=None,
        compress="lzw"
    ) as dst:

        dst.write(
            binary_mask,
            1
        )

    result = {
        "geotiff_path": str(geotiff_path),
        "geojson_path": None,
        "width": width,
        "height": height,
        "crs": crs.to_string()
    }

    # ----------------------------------------------
    # 输出 GeoJSON 多边形
    # ----------------------------------------------

    if export_geojson:

        features = []

        # 只提取目标区域
        geometries = shapes(
            binary_mask,
            mask=binary_mask == 1,
            transform=transform,
            connectivity=8
        )

        for index, (geometry, value) in enumerate(
            geometries,
            start=1
        ):

            if value != 1:
                continue

            # 转换到 WGS84 经纬度
            geometry_wgs84 = transform_geom(
                src_crs=crs,
                dst_crs="EPSG:4326",
                geom=geometry
            )

            features.append({
                "type": "Feature",

                "geometry": geometry_wgs84,

                "properties": {
                    "id": index,
                    "class": 1
                }
            })

        geojson = {
            "type": "FeatureCollection",
            "features": features
        }

        geojson_path = output_dir / (
            f"{mask_path.stem}_geo.geojson"
        )

        atomic_write_text(
            geojson_path,
            json.dumps(geojson, ensure_ascii=False, indent=2),
            action="写入地理坐标 GeoJSON",
        )

        result["geojson_path"] = str(
            geojson_path
        )

        result["polygon_count"] = len(features)

    return result