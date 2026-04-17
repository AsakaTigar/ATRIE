import os
path = 'main.tex'
with open(path, 'r') as f:
    content = f.read()

injection = r'''\copyrightyear{2026}
\acmYear{2026}
\setcopyright{cc}
\setcctype{by}
\acmConference[ICMR '26]{International Conference on Multimedia Retrieval}{June 16--19, 2026}{Amsterdam, Netherlands}
\acmBooktitle{International Conference on Multimedia Retrieval (ICMR '26), June 16--19, 2026, Amsterdam, Netherlands}
\acmDOI{10.1145/3805622.3810570}
\acmISBN{979-8-4007-2617-0/2026/06}

'''

if '\\begin{document}' in content:
    new_content = content.replace('\\begin{document}', injection + '\\begin{document}')
    with open(path, 'w') as f:
        f.write(new_content)
    print('Update successful')
else:
    print('Could not find start of document')
