import re

with open('build_template_poster.py', 'r', encoding='utf-8') as f:
    code = f.read()

# Font Size Updates
code = code.replace('font_size=22', 'font_size=26')
code = code.replace('font_size=21', 'font_size=24')
code = code.replace('font_size=30, bold=False', 'font_size=36, bold=False') # section titles
code = code.replace('"INTEGRATED DEHAZING AND OBJECT RECOGNITION FRAMEWORK FOR ADVANCED",\n    font_size=30', '"INTEGRATED DEHAZING AND OBJECT RECOGNITION FRAMEWORK FOR ADVANCED",\n    font_size=42')
code = code.replace('"DRIVER ASSISTANCE", font_size=30', '"DRIVER ASSISTANCE", font_size=42')
code = code.replace('"School of Computer Science and Engineering - Winter Semester 2025-2026",\n    font_size=19', '"School of Computer Science and Engineering - Winter Semester 2025-2026",\n    font_size=28')
code = code.replace('"Student: Pokala Gopi Lakshman (22BCE0585)    Guide: Prof. Gladys Gnana Kiruba B",\n    font_size=17', '"Student: Pokala Gopi Lakshman (22BCE0585)    Guide: Prof. Gladys Gnana Kiruba B",\n    font_size=24')

code = code.replace('font_size=20', 'font_size=24')
code = code.replace('font_size=19', 'font_size=24')
code = code.replace('font_size=18', 'font_size=24')
code = code.replace('font_size=17', 'font_size=24')
code = code.replace('font_size=16', 'font_size=20') # references
code = code.replace('font_size=15', 'font_size=18') # metric labels
code = code.replace('font_size=28', 'font_size=36') # metrics values
code = code.replace('font_size=14', 'font_size=20') # table text - wait, I need to replace 'Pt(14)'
code = code.replace('Pt(14)', 'Pt(20)')
code = code.replace('font_size=12', 'font_size=18') # image captions

# Adjust leading space for multi_text
code = code.replace('leading=1.05', 'leading=1.15')

# Write back
with open('build_template_poster.py', 'w', encoding='utf-8') as f:
    f.write(code)
print('Updated font sizes in build_template_poster.py')
