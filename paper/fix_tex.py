import os
path = 'main.tex'
with open(path, 'r') as f:
    content = f.read()

# Add a safety check for setcctype which is only in newer acmart
if '\\providecommand{\\setcctype}' not in content:
    content = content.replace('\\begin{document}', '\\providecommand{\\setcctype}[1]{}\n\\begin{document}')

with open(path, 'w') as f:
    f.write(content)
