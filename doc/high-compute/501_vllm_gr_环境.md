
## 环境搭建过程

下载模型：

```text
# 1. 设置跳过 smudge 的环境变量
set GIT_LFS_SKIP_SMUDGE=1

# 2. 克隆仓库（此时只会有 LFS 指针文件，体积很小）
git clone https://huggingface.co/OpenOneRec/OneRec-1.7B

# 3. 进入目录，单独拉取 LFS 文件
cd OneRec-1.7B
git lfs pull

```