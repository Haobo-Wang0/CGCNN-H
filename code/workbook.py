from pathlib import Path
import csv,sys,math
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter as letter
data=Path(sys.argv[1])
wb=Workbook()
wb.properties.creator="CGCNN-H"
wb.properties.title="Hamiltonian benchmarks for MAPbI3 | Tables S10 and S11"
out=Path(sys.argv[2])
wb.remove(wb.active)
tables={}
for sheet,src in [('Table S10','Table_S10'),('Table S11','Table_S11'),('Individual configurations','per_frame'),('Unrounded means','means')]:
 ws=wb.create_sheet(sheet)
 ws.sheet_view.showGridLines=False
 rows=list(csv.reader((data/(src+'.csv')).open(newline='')))
 heads=rows[0]
 ws.append(heads)
 for row in rows[1:]:
  def val(k,v):
   if k in {'case','geometry_sha256','system'}:return v
   return float(v) if k.endswith('_meV') or k=='time_ps' else int(v)
  ws.append([val(k,v) for k,v in zip(heads,row)])
 assert ws.max_row== (36 if src=='per_frame' else 10)
 ws.freeze_panes="D2"
 ws.auto_filter.ref=ws.dimensions
 ws.row_dimensions[1].height=40
 for c in ws[1]:
  c.fill=PatternFill("solid",fgColor='19344B')
  c.font=Font(name="Calibri",bold=True,color='FFFFFF')
  c.alignment=Alignment(horizontal="center",vertical="center",wrap_text=True)
  ws.column_dimensions[letter(c.column)].width= max(13,len(c.value)+3,len(str(ws.cell(2,c.column).value))+2 if c.value in ['case','system','geometry_sha256'] else 0)
 for i,row in enumerate(ws.iter_rows(min_row=2),2):
  ws.row_dimensions[i].height=20
  for cell in row:
   cell.alignment=Alignment(horizontal='left' if cell.column==1 else 'center',vertical="center")
   if cell.row%2==0:cell.fill=PatternFill("solid",fgColor="EAF1F6")
   if heads[cell.column-1].endswith('_meV'):cell.number_format='0.00' if src.startswith('Table') else '0.000000'
  if src.startswith('Table'):
   for j in range(3 if src=='Table_S10' else 4,len(row),2):
    lo,hi=sorted(row[j:j+2],key=lambda a:a.value)
    if lo.value<hi.value:lo.font=Font(name='Calibri',bold=True,color='005E64')
 tables[sheet]=list(ws.values)
ws=wb.create_sheet("Read me",0)
ws.sheet_view.showGridLines=False
ws.column_dimensions["A"].width=29
ws.column_dimensions["B"].width=100
for a,b in [
 (f"CGCNN-H v{Path(__file__).with_name('VERSION').read_text().strip()}", "Supporting data for Tables S10 and S11"),
 ("Coverage","The two tables share 35 configurations across nine supercells. Each mean gives equal weight to the configurations of that supercell."),
 ("Table S10","The SR and SR+LR models use separate weight files. Both include the volume-dependent onsite shift."),
 ("Table S11","Switching the explicit potential off and on leaves the SR+LR weights, hopping elements and volume correction unchanged."),
 ("Column key","SR_ind identifies the SR model. SR_off and SR_LR identify the LR off and LR on predictions of the SR+LR model, respectively."),
 ("Units","All errors are in meV. Time is in ps. Values in the first two tables are rounded to two decimals. Bold denotes the lower of two errors."),
 ("Hopping","Mean absolute error in intersite matrix elements below 13 Å, including periodic images. The onsite columns refer to diagonal onsite elements."),
 ("Band gap","Absolute error of the minimum conduction energy minus the maximum valence energy along Γ–X–Γ–R."),
 ("Near-gap bands","Mean absolute error for the ten highest valence and ten lowest conduction bands along the same path, using the original energy reference."),
 ("Traceability","Individual configurations include the frame identifier, geometry digest, k-point count and unrounded errors. The file code/benchmark.py in the release rebuilds these four tables.")]:
 ws.append([a,b])
 for c in ws[ws.max_row]:
  c.font=Font(name='Calibri',color=('FFFFFF' if c.row==1 else '173446'),bold=c.column==1 or c.row==1)
  c.fill=PatternFill("solid",fgColor='19344B' if c.row==1 else ('EAF1F6' if c.row%2==0 else 'FFFFFF'))
  c.alignment=Alignment(vertical='center',wrap_text=True,indent=1)
 ws.row_dimensions[ws.max_row].height=39 if ws.max_row!=1 else 28
# Keep the embedded spreadsheet theme portable across locales.
from openpyxl.writer.theme import theme_xml
import re
wb.loaded_theme = re.sub(r'<a:font script="(Hans|Hant)" typeface="[^"]+"',
                          r'<a:font script="\1" typeface="Calibri"', theme_xml).encode("utf-8")
wb.save(out)
read=load_workbook(out,read_only=True,data_only=True)
count=0
for sheet,values in tables.items():
 for i,(row,orig) in enumerate(zip(read[sheet].values,values,strict=True)):
  for j,(x,y) in enumerate(zip(row,orig,strict=True)):
   assert x==y or (type(y) in (int,float) and math.isclose(x,y,rel_tol=1e-14,abs_tol=1e-15))
   count+=int(sheet.startswith("Table") and i>0 and j>=3)
assert count==135
print("Validated",count,"table values and all unrounded rows.")
