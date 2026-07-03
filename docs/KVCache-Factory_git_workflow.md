# KVCache-Factory 二次开发 Git 操作手册

> **适用场景**：在 `IB_Evict` 项目中基于 `KVCache-Factory` 进行二次开发，同时保留同步原作者更新的能力。
>
> **主项目**：`IB_Evict`
>
> **外部基础项目**：`Zefan-Cai/KVCache-Factory`
>
> **推荐策略**：fork 原作者仓库，在自己的 fork 中进行功能开发；`IB_Evict` 通过 submodule 引用自己的 fork。

---

## 1. 推荐分支模型

建议在自己的 `KVCache-Factory` fork 中维护以下几条线：

```text
upstream/main        原作者仓库的 main，只读，不直接修改
origin/vendor-main   你 fork 中同步原作者代码的干净分支
origin/main          你的稳定二次开发主线，GitHub 默认展示
origin/feature/xxx   某个具体功能的开发分支
```

各分支职责：

```text
upstream/main  = 原作者最新代码
vendor-main    = 原作者代码的同步线，不写自己的代码
main           = 你的稳定版本，包含已经完成并测试过的改动
feature/xxx    = 单个功能的临时开发分支
```

核心流向：

```text
原作者更新：
upstream/main -> vendor-main -> main

你的功能开发：
main -> feature/xxx -> main
```

这样做的好处是：

1. `vendor-main` 始终干净，方便确认原作者更新内容。
2. `main` 可以作为你自己的稳定版本，GitHub 默认页面也能展示你的修改。
3. 每个独立功能都在 `feature/xxx` 上开发，测试通过后再合入 `main`。
4. 如果和原作者代码发生冲突，冲突集中在 `main` 或具体 `feature` 分支上解决，不污染 `vendor-main`。

---

## 2. 初始设置

以下命令在 `KVCache-Factory` 仓库目录内执行。

如果当前目录是 `IB_Evict` 主项目，可以先进入 submodule：

```bash
cd projects/KVCache-Factory
```

### 2.1 配置 remote

假设你已经 fork 了原作者项目：

```text
原作者仓库：Zefan-Cai/KVCache-Factory
你的 fork：PuLing0/KVCache-Factory
```

配置方式：

```bash
git remote set-url origin git@github.com:PuLing0/KVCache-Factory.git
git remote add upstream https://github.com/Zefan-Cai/KVCache-Factory.git
```

检查 remote：

```bash
git remote -v
```

期望看到类似结果：

```text
origin    git@github.com:PuLing0/KVCache-Factory.git (fetch)
origin    git@github.com:PuLing0/KVCache-Factory.git (push)
upstream  https://github.com/Zefan-Cai/KVCache-Factory.git (fetch)
upstream  https://github.com/Zefan-Cai/KVCache-Factory.git (push)
```

### 2.2 创建 vendor-main

`vendor-main` 是原作者代码的干净同步分支。

```bash
git fetch upstream
git checkout -b vendor-main upstream/main
git push -u origin vendor-main
```

后续不要在 `vendor-main` 上写自己的代码。

### 2.3 准备自己的 main

如果你希望 GitHub 默认展示你的二次开发版本，可以让自己的 `main` 作为稳定开发主线：

```bash
git checkout main
git push -u origin main
```

后续所有已经完成、测试通过的功能，最终都合入 `main`。

---

## 3. 开发一个新功能

不要直接在 `main` 上写功能代码。推荐从 `main` 新建功能分支：

```bash
git checkout main
git pull origin main
git checkout -b feature/ib-evict
```

然后修改代码、运行测试。

提交功能分支：

```bash
git add .
git commit -m "Add IB Evict method"
git push -u origin feature/ib-evict
```

如果功能还没完成，可以继续在 `feature/ib-evict` 上追加提交：

```bash
git add .
git commit -m "Refine IB Evict scoring"
git push
```

---

## 4. 功能完成后合入 main

功能测试通过后，把功能分支合入自己的稳定主线 `main`：

```bash
git checkout main
git pull origin main
git merge --no-ff feature/ib-evict
git push origin main
```

这里使用 `--no-ff` 的原因是保留功能分支的合并记录，后续查历史时能看出这个功能是独立开发后合入的。

如果不想保留 merge commit，也可以使用 rebase/squash 工作流，但研究项目中保留功能合并记录通常更直观。

合并后，如果这个功能分支不再需要，可以删除远程分支：

```bash
git branch -d feature/ib-evict
git push origin --delete feature/ib-evict
```

---

## 5. 同步原作者更新

当原作者 `Zefan-Cai/KVCache-Factory` 有更新时，先更新干净同步线 `vendor-main`：

```bash
git fetch upstream
git checkout vendor-main
git merge --ff-only upstream/main
git push origin vendor-main
```

`--ff-only` 的作用是保证 `vendor-main` 只做快进更新。如果这里失败，通常说明 `vendor-main` 被人为改过，需要先检查原因。

然后把原作者更新合入自己的稳定主线 `main`：

```bash
git checkout main
git pull origin main
git merge vendor-main
```

如果没有冲突，直接推送：

```bash
git push origin main
```

如果有冲突，参考下一节处理。

---

## 6. 冲突处理

冲突通常发生在这种情况下：

1. 原作者修改了某个文件的一段代码。
2. 你也在自己的 `main` 或 `feature/xxx` 中修改了同一段代码。
3. Git 无法自动判断应该保留哪一版。

冲突文件中会出现类似标记：

```text
<<<<<<< HEAD
你当前分支上的代码
=======
被合入分支上的代码
>>>>>>> vendor-main
```

处理原则：

1. 不要机械地只保留一边。
2. 先理解原作者更新解决了什么问题。
3. 再理解你自己的改动实现了什么功能。
4. 手动整理出最终应该保留的版本。
5. 删除 `<<<<<<<`、`=======`、`>>>>>>>` 这些冲突标记。

解决完成后：

```bash
git add path/to/conflicted_file.py
git commit
git push origin main
```

如果冲突发生在 rebase 流程中，则用：

```bash
git add path/to/conflicted_file.py
git rebase --continue
```

---

## 7. 功能开发期间同步原作者更新

如果你正在 `feature/ib-evict` 上开发，同时原作者更新了代码，推荐先让 `main` 吸收原作者更新，再让功能分支跟上 `main`。

### 7.1 更新 vendor-main

```bash
git fetch upstream
git checkout vendor-main
git merge --ff-only upstream/main
git push origin vendor-main
```

### 7.2 合入 main

```bash
git checkout main
git pull origin main
git merge vendor-main
git push origin main
```

如果这里有冲突，在 `main` 上解决并测试。

### 7.3 更新功能分支

回到功能分支：

```bash
git checkout feature/ib-evict
git rebase main
```

如果有冲突，解决后继续：

```bash
git add path/to/conflicted_file.py
git rebase --continue
```

rebase 完成后推送：

```bash
git push origin feature/ib-evict --force-with-lease
```

`--force-with-lease` 用于更新远程功能分支的历史，比普通 `--force` 更安全。

如果该功能分支有多人协作，不建议 rebase，可以改用：

```bash
git checkout feature/ib-evict
git merge main
git push origin feature/ib-evict
```

---

## 8. 在 IB_Evict 主项目中更新 submodule

`IB_Evict` 主项目不直接保存 `KVCache-Factory` 的全部源码历史，而是保存 submodule 指针。这个指针指向 `KVCache-Factory` 的某个具体 commit。

推荐让 submodule 指向你自己的 fork：

```bash
cd /Users/sijuzheng/research/2026-Q1/project/IB_Evict
git config submodule.projects/KVCache-Factory.url git@github.com:PuLing0/KVCache-Factory.git
git submodule sync projects/KVCache-Factory
```

进入 submodule 并切换到你的稳定主线：

```bash
cd projects/KVCache-Factory
git remote set-url origin git@github.com:PuLing0/KVCache-Factory.git
git checkout main
git pull origin main
```

回到 `IB_Evict` 主项目，提交 submodule 指针变化：

```bash
cd ../..
git add .gitmodules projects/KVCache-Factory
git commit -m "Update KVCache-Factory submodule"
git push origin main
```

以后每次 `KVCache-Factory` 的代码更新后，只要 `IB_Evict` 需要引用新的版本，都要回到主项目提交一次 submodule 指针：

```bash
cd /Users/sijuzheng/research/2026-Q1/project/IB_Evict/projects/KVCache-Factory
git checkout main
git pull origin main

cd ../..
git add projects/KVCache-Factory
git commit -m "Update KVCache-Factory submodule"
git push origin main
```

---

## 9. 克隆和恢复环境

别人克隆 `IB_Evict` 时，推荐使用：

```bash
git clone --recurse-submodules git@github.com:PuLing0/IB_Evict.git
```

如果已经普通克隆了，再初始化 submodule：

```bash
git submodule update --init --recursive
```

如果 submodule URL 后续从原作者仓库改成了你的 fork，可以同步配置：

```bash
git submodule sync --recursive
git submodule update --init --recursive
```

---

## 10. 常用检查命令

查看当前分支：

```bash
git branch --show-current
```

查看所有本地和远程分支：

```bash
git branch -a
```

查看 remote：

```bash
git remote -v
```

查看工作区状态：

```bash
git status
```

查看 submodule 状态：

```bash
git submodule status
```

在 `IB_Evict` 主项目中查看 submodule 是否有指针变化：

```bash
git status --short
```

如果看到类似：

```text
 M projects/KVCache-Factory
```

说明 submodule 指向的 commit 变了，需要决定是否提交这个指针变化。

---

## 11. 推荐实践

1. `vendor-main` 只同步原作者，不写自己的代码。
2. `main` 保持可运行、可复现，不提交半成品。
3. 每个独立功能使用一个 `feature/xxx` 分支。
4. 功能合入 `main` 前至少运行一次核心测试或实验脚本。
5. 尽量把自己的方法放在新增文件、新模块、新配置中，减少直接改原作者核心逻辑。
6. 同步原作者更新时，先更新 `vendor-main`，再合入 `main`。
7. `IB_Evict` 主项目只提交 submodule 指针，不在主项目里直接混入 `KVCache-Factory` 的内部 Git 历史。

---

## 12. 最简流程总结

开发自己的功能：

```bash
git checkout main
git pull origin main
git checkout -b feature/xxx

# 修改和测试

git add .
git commit -m "Add xxx"
git push -u origin feature/xxx

git checkout main
git merge --no-ff feature/xxx
git push origin main
```

同步原作者更新：

```bash
git fetch upstream

git checkout vendor-main
git merge --ff-only upstream/main
git push origin vendor-main

git checkout main
git merge vendor-main
git push origin main
```

更新 `IB_Evict` 的 submodule 指针：

```bash
cd /Users/sijuzheng/research/2026-Q1/project/IB_Evict/projects/KVCache-Factory
git checkout main
git pull origin main

cd ../..
git add projects/KVCache-Factory
git commit -m "Update KVCache-Factory submodule"
git push origin main
```
