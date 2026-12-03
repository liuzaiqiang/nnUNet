# 数据适配与阻塞项

EMCAD 原始路径：项目上四级 data/Synapse/train_npz、test_vol_h5、lists/lists_Synapse；polyp/target/ColonDB/{train,val,test}/{images,masks}。参考 sh/start_train_synapse.sh:83–86、sh/start_train_polyp.sh:159–185。不能把上述目录直接当成 nnU-Net raw 格式。
新增默认共享目录 data/nnUNet_raw 和 data/nnUNet_preprocessed，原始数据不得被覆盖。新增原生格式转换工具 research/stage_native.py，ColonDB 按现有 train/val/test 配对、RGB PNG 链接及 0/1 mask 转换；Synapse 仅接受明确 manifest 中的真实 NIfTI，检查空间及标签。没有实现 EMCAD NPZ/H5 的直接转换。转换真实数据尚未执行。Synapse 需要完整真实 CT NIfTI 与对应标签和空间元数据；如果只有 EMCAD NPZ/H5，必须先核查切片完整性、归一化、病例 ID、spacing，不允许虚构 NIfTI 物理空间。ColonDB 需要 RGB 无损 PNG，单通道整数 0/1 mask；不得直接将 255 当类别 255。转换需建立原图、mask、case ID 对照。官方 NaturalImage2DIO RGB 用一份 case_0000.png，channel_names 三项。测试标签另放独立目录，不参与规划。
每个原生 DatasetXXX_Name 需 dataset.json、imagesTr、labelsTr、imagesTs，并在 preprocessed 对应目录放 splits_final.json，格式 [{"train":["caseA"],"val":["caseB"]}]。示例不是实际病例编号。预检会检查样本 ID、类别、通道、文件存在、空文件、划分覆盖和交叉。患者/视频级泄漏、图像内容重复、真实像素/空间几何尚未核验。

Synapse manifest 例（示例 ID 与路径非真实数据）：[{"id":"case0001","split":"train","image":"/actual/img.nii.gz","mask":"/actual/gt.nii.gz"}]；必须包含 train/val/test 三个非空划分。病例 ID 与原 EMCAD 列表的匹配必须人工审核，不能从该示例推断真实划分。转换器会拒绝重复 ID、精确重复解码图像及非法标签，视频级重复仍待核查。
