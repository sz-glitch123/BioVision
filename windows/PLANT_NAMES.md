# 植物中文名与检索别名 / Plant names and aliases

## 来源与边界

本地名录按模型完整学名精确匹配。中文名是可检索的常用名，同名异物、地域差异及分类学修订都可能存在。物种身份以学名及对应的模型编号为准。中文名称覆盖率与图像识别准确率是两个不同指标。

主来源为 iNaturalist contributors，[iNaturalist Taxonomy Darwin Core Archive](https://www.inaturalist.org/taxa/inaturalist-taxonomy.dwca.zip)，`eml.xml` 标注发布日期 2026-12-01。直接下载地址随月份更新。所用压缩包的 SHA-256 如下。

```text
e7901520bc36329dc3f8f24fb9175b729b832252576e8e619ce4cd28271b2961
```

官方归档中的 `intellectualRights` 说明分类事实在许多司法辖区可能不受知识产权限制，没有给这份归档标注明确的 CC 许可证。[GBIF 收录的 iNaturalist Taxonomy](https://www.gbif.org/dataset/738041eb-6a2d-449f-8007-0ee4793195d3) 是另一个版本，其 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 标注不能自动套用到此归档。本次仅在本地提取精确匹配的分类名称。公开源码保留生成方法和来源说明，排除归档、生成的中文名表及来源追踪表。公开再分发数据前须单独核实相应条款并保留署名。本次未使用来源中的图片、说明文本或个人信息。

以下三个物种按中国科学院植物研究所植物智的同名条目核对，保留原始模型使用的学名组合。仅引用名称事实，网站的图文权利归各自权利人。

- [樟 Cinnamomum camphora](https://www.iplant.cn/fsz/info/Cinnamomum%20camphora) 与[香樟、樟树别名](https://www.iplant.cn/info/Camphora%20officinarum?id=C814D934A0BE282C&t=b)
- [朱槿 Hibiscus rosa-sinensis](https://www.iplant.cn/fsz/info/Hibiscus%20rosa-sinensis) 与[扶桑、佛桑别名](https://www.iplant.cn/info/%E6%9C%B1%E6%A7%BF)
- [花菱草 Eschscholzia californica](https://www.iplant.cn/npc/info/1049)

## 本地生成

仅需 Python 3.11 或更新版本的标准库。先把上述压缩包另存为 `inaturalist-taxonomy.dwca.zip`，再从 Windows 源码目录执行以下命令。脚本只读本地输入文件，不发送网络请求。

```powershell
python build_plant_names.py --archive inaturalist-taxonomy.dwca.zip --config species_eva02/config.json --out .
```

如果公开下载已轮换，脚本会拦截校验值不同的归档。核对新版本来源、许可、字段和发布日期之后，才可显式传入 `--accept-new-snapshot`。新版本结果可能变化，需重新统计并重建应用的 SQLite 目录。接口中的 `--out` 可改为任意独立输出目录。

1. 在 10,000 维 iNat21 分类配置中，依据 `label_descriptions` 最后一个逗号后的 `Plant` 分组筛选 4,271 个学名。保留模型顺序，不对模型输出编号重新映射。
2. 对 `taxa.csv` 仅取 `kingdom=Plantae`、`taxonRank=species` 的两个词构成的完整学名。科学名称精确相同且只有单一分类编号时才采用。不同拼写、不确定异名及未匹配项不会模糊合并。
3. 按归档内部分类编号关联 `VernacularNames-chinese-simplified.csv` 与 `VernacularNames-chinese-traditional.csv`。剔除括注、非汉字、明显非物种级标签和异常长度，优先简体中文，缺失时保留来源提供的繁体。选取对照过的常见名或按地区及登记时间确定展示名。同一来源中剩余合格名称去重后供查询。未调用机器翻译。
4. 三个单独核实的中文名使用上方植物智条目。没有可靠中文名时显示已有英文名或学名。模型内有 44 个物种的英文名字段与学名相同，其中 17 个也未匹配到中文名。

| 输出文件 | 用途与本次核验 |
| --- | --- |
| `plant_names.json` | 精细识别的学名到中文名映射，共 3,344 个。其中 3,209 个来自简体中文表、132 个来自繁体中文表、3 个由植物智核实。其余 927 个未列出中文名 |
| `plant_aliases.json` | 599 个精细学名的 820 个附加中文别名，排除已展示的主名 |
| `broad_plant_names.json` | 44,517 个可用于广谱名录的中文名。须按实际检索索引的学名取交集。文件行数不代表可识别物种数 |
| `plant_name_sources.json` | 私用核验表，含归档校验值和精细物种来源。iNaturalist 的 `taxon_id` 可在 `https://www.inaturalist.org/taxa/{taxon_id}` 核对。运行应用无需此表 |

### 检索用例

| 查询 | 应命中的学名 | 核对来源 |
| --- | --- | --- |
| 向日葵 | Helianthus annuus | [57983](https://www.inaturalist.org/taxa/57983) |
| 莲、荷花 | Nelumbo nucifera | [82814](https://www.inaturalist.org/taxa/82814) |
| 龟背竹 | Monstera deliciosa | [122521](https://www.inaturalist.org/taxa/122521) |
| 番茄、西红柿 | Solanum lycopersicum | [51737](https://www.inaturalist.org/taxa/51737) |
| 马铃薯、土豆 | Solanum tuberosum | [53858](https://www.inaturalist.org/taxa/53858) |

## English

The local builder joins exact scientific names in the EVA-02 iNat21 Plant group to unique species-level Plantae records in the December 2026 iNaturalist taxonomy archive. It prioritizes the simplified Chinese table, falling back to traditional Chinese, and includes three individually checked botanical names from iPlant. A match is a vernacular label, not evidence of predictive accuracy. Retain scientific names for disambiguation.

Run the command above with a separately obtained Darwin Core archive. The script reads local files and never connects to a server. Check provenance, rights and schema before allowing a different monthly snapshot. The direct archive's metadata discusses the factual nature of taxonomic information without specifying an explicit Creative Commons license. The GBIF listing concerns a different snapshot. Keep the archive, generated mappings and private audit output outside published code, and review redistribution rights separately.
