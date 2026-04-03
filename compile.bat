@echo off
cd /d "%~dp0"
echo Compiling paper...
pdflatex -interaction=nonstopmode paper.tex
bibtex paper
pdflatex -interaction=nonstopmode paper.tex
pdflatex -interaction=nonstopmode paper.tex
echo.
echo Done! Check paper.pdf
pause
