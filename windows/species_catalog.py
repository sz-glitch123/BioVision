"""Offline catalogue, using the exact installed class lists. No inference or networking."""

import csv, sqlite3, unicodedata
import json
from pathlib import Path
import tkinter as tk
from tkinter import ttk

ROOT = Path(__file__).resolve().parent
DB = ROOT / "species_catalog.sqlite"
PRECISE, BROAD, SKETCH, PLANT, PLANT_BROAD = 1, 2, 8, 16, 32
FILTERS = {
    "全部模式": 0, "精细分类": PRECISE | PLANT, "广谱候选": BROAD | PLANT_BROAD, "手绘动物": SKETCH,
}
KINGDOMS = {"全部生物": 0, "动物": PRECISE | BROAD | SKETCH, "植物": PLANT | PLANT_BROAD}
MODE_NAMES = (
    (PRECISE, "精细动物"), (PLANT, "精细植物"), (BROAD, "动物候选"),
    (PLANT_BROAD, "植物候选"), (SKETCH, "手绘动物"),
)
PAGESIZE = 80
ALIASES = {
    "Turritopsis dohrnii": ("灯塔水母 / 多赫灯塔水母", "Immortal jellyfish", "水母"),
    "Paralichthys olivaceus": ("牙鲆", "", "比目鱼 鲽形目"),
    "Pleuronectes platessa": ("欧洲鲽", "", "比目鱼 鲽形目"),
    "Hippoglossus hippoglossus": ("大西洋庸鲽", "", "比目鱼 鲽形目"),
    "Solea solea": ("欧洲舌鳎", "", "比目鱼 鲽形目"),
    "Scophthalmus maximus": ("大菱鲆", "", "比目鱼 多宝鱼 鲽形目"),
    "Bothus lunatus": ("月斑鲆", "", "比目鱼 鲽形目"),
    "Crocodylus niloticus": ("尼罗鳄", "Nile crocodile", "鳄鱼"),
}
SKETCH_NAMES = (
    ("猫", "cat"),
    ("狗", "dog"),
    ("鸟", "bird"),
    ("鱼", "fish"),
    ("兔子", "rabbit"),
    ("大象", "elephant"),
    ("马", "horse"),
    ("绵羊", "sheep"),
)


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", str(s)).casefold().split())


def join_names(*fields):
    items = {}
    for text in fields:
        if text and text.strip():
            items.setdefault(norm(text), text.strip())
    return " / ".join(items.values())


def build_database(data_dir, target, taxonomy=None):
    data_dir, target = Path(data_dir), Path(target)
    if target.exists():
        raise FileExistsError(target)
    with (data_dir / "animal_species_labels.csv").open(encoding="utf-8-sig", newline="") as f:
        precise = {
            norm(sci): (sci, en, cn, group) for _, sci, en, cn, group, *_ in list(csv.reader(f))[1:]
        }
    from animal_species import plant_categories
    from plant_names import chinese_name, aliases

    plants = {
        norm(x["scientific"]): (x["scientific"], x["common"], x["chinese"], "植物")
        for x in plant_categories()
    }
    if not precise or len(plants) != 4271:
        raise ValueError("动植物分类表不完整")
    animal_table = taxonomy or data_dir / "species_broad" / "animal_taxonomy.csv"
    plant_table = animal_table.with_name("plant_taxonomy.csv")
    # The upstream broad tables contain a few cross-kingdom homonyms.
    # Keep those rows separate and omit ambiguous common names from retrieval.
    def keys(table):
        if table.is_file():
            with table.open(encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    yield norm(row["scientific"])

    animal_keys = set(keys(animal_table)) | set(precise)
    ambiguous = animal_keys.intersection(keys(plant_table)) | animal_keys.intersection(plants)
    del animal_keys
    (data_dir / "ambiguous_names.json").write_text(
        json.dumps(sorted(ambiguous), ensure_ascii=False), "utf-8"
    )
    con = sqlite3.connect(target)
    con.execute(
        "CREATE TABLE entries (id INTEGER PRIMARY KEY, scientific TEXT, english TEXT, chinese TEXT, taxonomy TEXT, modes INTEGER, search_text TEXT)"
    )

    def species_row(sci, en, cn, group, modes, taxonomy="", extra=""):
        a_cn, a_en, a_terms = ("", "", "")
        if modes & (PRECISE | BROAD):
            a_cn, a_en, a_terms = ALIASES.get(sci, ("", "", ""))
        cn = join_names(cn, a_cn)
        en = join_names(en, a_en)
        taxonomy = join_names(group, taxonomy)
        return (
            sci,
            en,
            cn,
            taxonomy,
            modes,
            norm(" ".join((sci, en, cn, taxonomy, a_terms, extra))),
        )

    sql = "INSERT INTO entries(scientific,english,chinese,taxonomy,modes,search_text) VALUES (?,?,?,?,?,?)"

    def entries(table, fine, fine_flag, broad_flag, kingdom):
        found = set()
        if table.is_file():
            with table.open(encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    sci = row["scientific"].strip()
                    key = norm(sci)
                    if not key:
                        continue
                    en = "" if key in ambiguous else row.get("common", "")
                    tax = " / ".join(row[k] for k in ("phylum", "class", "order", "family") if row.get(k))
                    flags = broad_flag
                    cn = ""
                    group = kingdom
                    if key in fine:
                        sci, primary, cn, group = fine[key]
                        en = join_names(primary, en)
                        found.add(key)
                        flags |= fine_flag
                    if fine_flag == PLANT:
                        cn = join_names(cn or chinese_name(sci), *aliases(sci))
                    yield species_row(sci, en, cn, group, flags, tax)
        for key, (sci, en, cn, group) in fine.items():
            if key not in found:
                if fine_flag == PLANT:
                    cn = join_names(cn, *aliases(sci))
                yield species_row(sci, en, cn, group, fine_flag)

    con.executemany(sql, entries(animal_table, precise, PRECISE, BROAD, "动物"))
    con.executemany(sql, entries(plant_table, plants, PLANT, PLANT_BROAD, "植物"))
    con.executemany(sql, (species_row("", en, cn, "手绘类别", SKETCH) for cn, en in SKETCH_NAMES))
    con.execute("CREATE INDEX entries_scientific ON entries(scientific COLLATE NOCASE, chinese COLLATE NOCASE)")
    con.execute("CREATE INDEX entries_modes ON entries(modes)")
    con.execute("PRAGMA user_version = 2")
    con.commit()
    counts = {
        name: con.execute("SELECT COUNT(*) FROM entries WHERE modes & ?", (flag,)).fetchone()[0]
        for flag, name in MODE_NAMES
    }
    expected = [len(precise), len(plants), 438540 if animal_table.exists() else 0,
                333494 if plant_table.exists() else 0, 8]
    if list(counts.values()) != expected:
        con.close()
        raise ValueError(f"标签数量异常 {counts}")
    assert con.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    con.close()
    return counts


class Catalog:
    def __init__(self, path=DB):
        self.con = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
        if self.con.execute("PRAGMA user_version").fetchone()[0] != 2:
            self.con.close()
            raise ValueError("请重新生成动植物查询目录")
        self.con.execute("PRAGMA mmap_size=268435456")

    def close(self):
        self.con.close()

    def search(self, query="", mode=0, page=0, page_size=PAGESIZE, kingdom=0):
        q = norm(query)
        terms = q.split()
        where = []
        params = []
        for mask in (mode, kingdom):
            if mask:
                where.append("(modes & ?) != 0")
                params.append(mask)
        for term in terms:
            where.append("instr(search_text, ?) > 0")
            params.append(term)
        condition = " WHERE " + " AND ".join(where) if where else ""
        total = self.con.execute("SELECT COUNT(*) FROM entries" + condition, params).fetchone()[0]
        page = max(0, min(page, max(0, (total - 1) // page_size)))
        # Exact scientific / common name matches first, then trained classes, then alphabetical.
        order = " ORDER BY scientific COLLATE NOCASE, chinese COLLATE NOCASE"
        rank = []
        if q:
            order = (
                " ORDER BY CASE WHEN lower(scientific)=? "
                "OR instr(' / ' || lower(english) || ' / ', ' / ' || ? || ' / ') > 0 "
                "OR instr(' / ' || chinese || ' / ', ' / ' || ? || ' / ') > 0 THEN 0 "
                "WHEN instr(lower(scientific),?)=1 OR instr(lower(english),?)=1 OR instr(chinese,?)=1 THEN 1 ELSE 2 END, "
                "CASE WHEN modes & 17 THEN 0 ELSE 1 END, scientific COLLATE NOCASE, chinese COLLATE NOCASE"
            )
            rank = [q] * 6
        rows = self.con.execute(
            "SELECT scientific,english,chinese,taxonomy,modes FROM entries"
            + condition
            + order
            + " LIMIT ? OFFSET ?",
            params + rank + [page_size, page * page_size],
        ).fetchall()
        return total, page, rows


def modes_label(modes):
    return " / ".join(name for flag, name in MODE_NAMES if modes & flag)


class CatalogWindow:
    def __init__(self, parent, initial="", data=DB):
        self.win = tk.Toplevel(parent)
        self.win.title("动植物识别 · 离线物种查询")
        self.win.geometry("980x640")
        self.win.minsize(770, 480)
        self.win.configure(bg="#edf3f6")
        self.catalog = Catalog(data)
        self.page = 0
        self.total = 0
        self.pending = None
        self.q = tk.StringVar(self.win, value=initial)
        self.filter = tk.StringVar(self.win, value="全部模式")
        self.kingdom = tk.StringVar(self.win, value="全部生物")
        self.status = tk.StringVar(self.win)
        self.detail = tk.StringVar(self.win, value="选择一行查看完整名称、分类及收录范围。")
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        bg = "#edf3f6"
        white = "#ffffff"
        ink = "#152c3a"
        muted = "#5e7480"
        teal = "#087e83"
        font = ("Microsoft YaHei UI", 10)
        head = tk.Frame(self.win, bg="#172a36")
        head.pack(fill="x")
        tk.Label(
            head, text="物种查询", font=("Microsoft YaHei UI", 19, "bold"), fg="white", bg="#172a36"
        ).pack(anchor="w", padx=20, pady=(14, 4))
        counts = [
            self.catalog.con.execute(
                "SELECT COUNT(*) FROM entries WHERE modes & ?", (flag,)
            ).fetchone()[0]
            for flag, _ in MODE_NAMES
        ]
        summary = "  /  ".join(f"{count:,} {name}" for count, (_, name) in zip(counts, MODE_NAMES))
        tk.Label(
            head,
            text="离线收录目录  ·  " + summary,
            font=font,
            fg="#b8d1db",
            bg="#172a36",
            anchor="w",
        ).pack(fill="x", padx=20, pady=(0, 13))
        search = tk.Frame(self.win, bg=bg)
        search.pack(fill="x", padx=18, pady=(15, 8))
        self.entry = tk.Entry(
            search, textvariable=self.q, font=("Microsoft YaHei UI", 12), relief="solid", bd=1
        )
        self.entry.pack(side="left", fill="x", expand=True, ipady=7, padx=(0, 8))
        self.kingdom_box = ttk.Combobox(
            search, textvariable=self.kingdom, values=tuple(KINGDOMS), state="readonly",
            width=9, font=font,
        )
        self.kingdom_box.pack(side="left", ipady=5, padx=(0, 8))
        self.combo = ttk.Combobox(
            search,
            textvariable=self.filter,
            values=tuple(FILTERS),
            state="readonly",
            width=13,
            font=font,
        )
        self.combo.pack(side="left", ipady=5, padx=(0, 8))
        tk.Button(
            search,
            text="查询",
            font=(font[0], 10, "bold"),
            bg=teal,
            fg="white",
            activebackground="#08696d",
            activeforeground="white",
            relief="flat",
            command=self.submit,
            padx=15,
            pady=7,
        ).pack(side="left")
        tk.Button(
            search,
            text="清空",
            font=font,
            bg="#e0ebf0",
            fg=ink,
            relief="flat",
            command=lambda: self.q.set(""),
            padx=9,
            pady=7,
        ).pack(side="left", padx=(7, 0))
        tk.Label(
            self.win,
            text="可输入中文名、英文名、拉丁学名或分类关键词。部分物种无可靠中文名/英文名，以学名为准。",
            font=font,
            fg=muted,
            bg=bg,
            anchor="w",
        ).pack(fill="x", padx=18, pady=(0, 8))
        frame = tk.Frame(self.win, bg=white)
        frame.pack(fill="both", expand=True, padx=18)
        style = ttk.Style(self.win)
        style.configure("Catalog.Treeview", rowheight=27, font=font)
        style.configure("Catalog.Treeview.Heading", font=(font[0], 10, "bold"))
        self.tree = ttk.Treeview(
            frame,
            columns=("chinese", "english", "scientific", "modes"),
            show="headings",
            style="Catalog.Treeview",
            selectmode="browse",
        )
        for name, label, width in (
            ("chinese", "中文名", 145),
            ("english", "英文名", 225),
            ("scientific", "学名", 250),
            ("modes", "收录模式", 170),
        ):
            self.tree.heading(name, text=label)
            self.tree.column(name, width=width, minwidth=100, stretch=True)
        vertical = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        horizontal = ttk.Scrollbar(frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        frame.grid_rowconfigure(0, weight=1)
        frame.grid_columnconfigure(0, weight=1)
        self.tree.tag_configure("alternate", background="#f2f7f9")
        self.tree.bind("<<TreeviewSelect>>", self.select_row)
        self.tree.bind("<Double-1>", self.copy_row)
        control = tk.Frame(self.win, bg=bg)
        control.pack(fill="x", padx=18, pady=8)
        tk.Label(control, textvariable=self.status, fg=muted, bg=bg, font=font).pack(side="left")
        self.next_btn = tk.Button(
            control,
            text="下一页",
            bg=teal,
            fg="white",
            relief="flat",
            command=lambda: self.move(1),
            padx=10,
            pady=4,
            font=font,
        )
        self.next_btn.pack(side="right")
        self.prev_btn = tk.Button(
            control,
            text="上一页",
            bg="#dce9ee",
            fg=ink,
            relief="flat",
            command=lambda: self.move(-1),
            padx=10,
            pady=4,
            font=font,
        )
        self.prev_btn.pack(side="right", padx=6)
        tk.Button(
            control,
            text="复制选中名称",
            bg=white,
            fg=ink,
            relief="solid",
            bd=1,
            command=self.copy_row,
            padx=8,
            pady=4,
            font=font,
        ).pack(side="right", padx=(0, 6))
        self.detail_box = tk.Label(
            self.win,
            textvariable=self.detail,
            bg=white,
            fg=ink,
            justify="left",
            anchor="w",
            font=font,
            padx=12,
            pady=8,
            wraplength=900,
        )
        self.detail_box.pack(fill="x", padx=18, pady=(0, 8))
        self.detail_box.bind(
            "<Configure>", lambda e: self.detail_box.configure(wraplength=max(300, e.width - 25))
        )
        tk.Label(
            self.win,
            text="精细分类显示模型收录的物种。广谱候选按相似度检索，仅供参考。手绘动物为类别。",
            font=("Microsoft YaHei UI", 9),
            fg=muted,
            bg=bg,
            wraplength=900,
            justify="left",
            anchor="w",
        ).pack(fill="x", padx=18, pady=(0, 10))
        self.q.trace_add("write", self.schedule)
        self.combo.bind("<<ComboboxSelected>>", lambda e: self.submit())
        self.kingdom_box.bind("<<ComboboxSelected>>", lambda e: self.submit())
        self.entry.bind("<Return>", lambda e: self.submit())
        self.win.bind("<Escape>", lambda e: self.close())
        self.refresh()
        self.entry.focus_set()

    def schedule(self, *_):
        if self.pending is not None:
            self.win.after_cancel(self.pending)
        self.pending = self.win.after(250, self.submit)

    def submit(self):
        if self.pending is not None:
            self.win.after_cancel(self.pending)
            self.pending = None
        self.page = 0
        self.refresh()

    def refresh(self):
        self.total, self.page, self.rows = self.catalog.search(
            self.q.get(), FILTERS[self.filter.get()], self.page, kingdom=KINGDOMS[self.kingdom.get()]
        )
        self.tree.delete(*self.tree.get_children())
        for i, (sci, en, cn, tax, flags) in enumerate(self.rows):
            self.tree.insert(
                "",
                "end",
                iid=str(i),
                values=(cn or "—", en or "—", sci or "—", modes_label(flags)),
                tags=("alternate",) if i % 2 else (),
            )
        pages = max(1, (self.total + PAGESIZE - 1) // PAGESIZE)
        self.status.set(f"共 {self.total:,} 条  ·  第 {self.page + 1}/{pages} 页")
        self.prev_btn.configure(state="normal" if self.page > 0 else "disabled")
        self.next_btn.configure(state="normal" if self.page + 1 < pages else "disabled")
        self.detail.set(
            "未找到符合条件的名称。可尝试学名，或切换为全部生物和全部模式。"
            if not self.rows
            else "选择一行查看完整名称、分类及收录范围。"
        )

    def move(self, delta):
        self.page += delta
        self.refresh()

    def select_row(self, event=None):
        sel = self.tree.selection()
        if not sel:
            return
        sci, en, cn, tax, flags = self.rows[int(sel[0])]
        self.detail.set(
            f"{join_names(cn, en, sci)}\n分类：{tax or '未提供'}  ｜  收录：{modes_label(flags)}"
        )

    def copy_row(self, event=None):
        sel = self.tree.selection()
        if not sel:
            return
        sci, en, cn, _, _ = self.rows[int(sel[0])]
        self.win.clipboard_clear()
        self.win.clipboard_append(sci or cn or en)

    def close(self):
        if self.pending is not None:
            self.win.after_cancel(self.pending)
            self.pending = None
        self.catalog.close()
        self.win.destroy()
