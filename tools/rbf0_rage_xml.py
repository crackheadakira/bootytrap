"""Turn one resource of `rbf0_tree.py --xml` output into the parser XML the game itself reads.

    python3 -I tools/rbf0_rage_xml.py <rbf0_tree xml> <out.xml>

`rbf0_tree.py` renders an RBF0 stream as generic `node`/`attr`/`value`/`text` elements with offsets. The game's parser
also loads plain XML (it picks the format from the first bytes), where a node is an element of its name, an attribute
stays an attribute, a typed value is `<name value="..."/>` and text is the element's text. The result can be edited
and served to the game in place of the original, e.g. with gta6rt's BOOTYTRAP_FILE_REPLACE.
"""
import argparse
import sys
import xml.etree.ElementTree as ET


def convert(src):
    out = ET.Element(src.get("name"))
    for child in src:
        if child.tag == "attr":
            out.set(child.get("name"), child.text or "")
        elif child.tag == "text":
            out.text = (child.text or "").rstrip("\0")
        elif child.tag == "value":
            ET.SubElement(out, child.get("name")).set("value", child.text or "")
        elif child.tag == "node":
            out.append(convert(child))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", help="an XML file written by rbf0_tree.py --xml")
    ap.add_argument("out", help="parser XML output path")
    args = ap.parse_args()
    root = ET.parse(args.source).getroot()
    top = root.find("node") if root.tag == "rbf0" else None
    if top is None:
        sys.exit("error: no rbf0 resource node in " + args.source)
    tree = ET.ElementTree(convert(top))
    ET.indent(tree, space="  ")
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write('<?xml version="1.0" encoding="utf-8" standalone="yes"?>\n')
        tree.write(f, encoding="unicode")
        f.write("\n")


if __name__ == "__main__":
    main()
