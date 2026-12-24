"""Build per-task label and split tables (no model run). Provisional boundaries, to be confirmed on validation counts.
Output: data/labels/{D,R,A,P}.parquet and docs/labels_report.md"""
import pandas as pd, numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
TB=ROOT/"data/adventureworks_bak/tables"; OUT=ROOT/"data/labels"; OUT.mkdir(exist_ok=True)
rd=lambda n: pd.read_parquet(TB/f"{n}.parquet")
rep=[]
def summarize(name,df,cls=True):
    rows=[]
    for sp in ["train","val","test"]:
        x=df[df.split==sp]
        if cls: rows.append((sp,len(x),int(x.label.sum()),f"{x.label.mean():.3f}" if len(x) else "-"))
        else: rows.append((sp,len(x),"-",f"zero share {(x.label==0).mean():.3f}" if len(x) else "-"))
    return rows
def table(rows,cls=True):
    h="| split | rows | positives | "+("rate" if cls else "note")+" |\n|---|---|---|---|\n"
    return h+"\n".join(f"| {a} | {b:,} | {c if c=='-' else format(c,',')} | {d} |" for a,b,c,d in rows)

# ---- D: WorkOrder lateness; seed time = StartDate; split by StartDate
w=rd("Production.WorkOrder")
D=pd.DataFrame({"WorkOrderID":w.WorkOrderID,"seed_time":w.StartDate,"label":(w.EndDate>w.DueDate).astype(int)})
D["split"]=np.where(D.seed_time<"2013-07-01","train",np.where(D.seed_time<"2014-01-01","val","test"))
D.to_parquet(OUT/"D.parquet"); rep.append(("D: work-order lateness","seed = WorkOrder.StartDate. train < 2013-07-01, val 2013-07 to 2013-12, test >= 2014-01-01 (provisional)",table(summarize("D",D))))

# ---- A: purchase-line rejection; seed time = header OrderDate
pdl=rd("Purchasing.PurchaseOrderDetail"); ph=rd("Purchasing.PurchaseOrderHeader")[["PurchaseOrderID","OrderDate"]]
m=pdl.merge(ph,on="PurchaseOrderID")
A=pd.DataFrame({"PurchaseOrderID":m.PurchaseOrderID,"PurchaseOrderDetailID":m.PurchaseOrderDetailID,"seed_time":m.OrderDate,"label":(m.RejectedQty>0).astype(int)})
A["split"]=np.where(A.seed_time<"2013-06-01","train",np.where(A.seed_time<"2014-01-01","val","test"))
A.to_parquet(OUT/"A.parquet"); rep.append(("A: purchase-line rejection","seed = header OrderDate. train < 2013-06-01, val 2013-06 to 2013-12, test >= 2014-01-01 (provisional)",table(summarize("A",A))))

# ---- R: customer repeat purchase; cutoffs; label = any order in [cutoff, cutoff+90d)
h=rd("Sales.SalesOrderHeader")[["CustomerID","OrderDate"]]
def make_cut(cut,split):
    cut=pd.Timestamp(cut); hist=h[h.OrderDate<cut].CustomerID.unique()
    fut=set(h[(h.OrderDate>=cut)&(h.OrderDate<cut+pd.Timedelta(days=90))].CustomerID)
    return pd.DataFrame({"CustomerID":hist,"seed_time":cut,"label":[int(c in fut) for c in hist],"split":split})
train_cuts=pd.date_range("2012-01-01","2013-09-01",freq="MS")
R=pd.concat([make_cut(c,"train") for c in train_cuts]+[make_cut("2013-12-01","val"),make_cut("2014-03-01","test")],ignore_index=True)
R.to_parquet(OUT/"R.parquet")
per=R.groupby(["split","seed_time"]).label.agg(["size","sum"]).reset_index()
rep.append(("R: customer repeat purchase (90 days)","seed = (Customer, cutoff). train cutoffs monthly 2012-01 to 2013-09 (labels end before 2013-12-01), val cutoff 2013-12-01, test cutoff 2014-03-01 (provisional)",table(summarize("R",R))+"\n\nRows per cutoff (size, positives):\n\n"+"| split | cutoff | rows | positives |\n|---|---|---|---|\n"+"\n".join(f"| {r.split} | {r.seed_time.date()} | {r['size']:,} | {int(r['sum']):,} |" for _,r in per.iterrows())))

# ---- P: product demand; (Product, month cutoff); label = log1p(units sold in that calendar month)
d=rd("Sales.SalesOrderDetail")[["SalesOrderID","ProductID","OrderQty"]].merge(rd("Sales.SalesOrderHeader")[["SalesOrderID","OrderDate"]],on="SalesOrderID")
d["m"]=d.OrderDate.dt.to_period("M"); mp=d.groupby(["ProductID","m"]).OrderQty.sum().unstack(fill_value=0)
months=pd.period_range("2011-06","2014-05",freq="M"); mp=mp.reindex(columns=months,fill_value=0)
rows=[]
for i in range(12,len(months)):
    hist=mp.iloc[:,:i]; ok=hist.sum(axis=1)>0
    first=(hist.gt(0).values.argmax(axis=1))
    cut=months[i].start_time
    sp="train" if months[i]<pd.Period("2013-06") else ("val" if months[i]<pd.Period("2013-10") else "test")
    rows.append(pd.DataFrame({"ProductID":mp.index[ok],"seed_time":cut,"units":mp.iloc[:,i][ok].values,"months_since_first_sale":(i-first[ok.values]),"split":sp}))
P=pd.concat(rows,ignore_index=True); P["label"]=np.log1p(P.units)
P.to_parquet(OUT/"P.parquet")
per=P.groupby(["split","seed_time"]).size().reset_index(name="n")
rep.append(("P: product demand (log1p units next month)","seed = (Product, month cutoff). train cutoffs 2012-06 to 2013-05, val 2013-06 to 2013-09, test 2013-10 to 2014-05; a product enters once it has any earlier sale (minimum-history rule pending; months_since_first_sale is stored)",
  table(summarize("P",P,cls=False),cls=False)+"\n\nRows with months_since_first_sale < 3: "+", ".join(f"{sp} {int(((P.split==sp)&(P.months_since_first_sale<3)).sum()):,}" for sp in ["train","val","test"])))

txt="# Label and split tables (provisional)\n\nBuilt by `scripts/build_labels.py` on 2026-12-24. No model has been run. Boundaries are provisional and are confirmed from validation-only counts before the addendum. Label files are in `data/labels/` (git-ignored) and contain only ids, seed time, label and split; no column that defines the label is included.\n\n"
for t,desc,tab in rep: txt+=f"## {t}\n\n{desc}\n\n{tab}\n\n"
(ROOT/"docs/labels_report.md").write_text(txt); print(txt)
