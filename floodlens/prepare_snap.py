"""Generate reproducible SNAP processing graphs for the downloaded real pair."""
import argparse
import json
import shutil
import subprocess
import xml.etree.ElementTree as E
from pathlib import Path


def graph(source, target, bbox, noise_corrected):
    root = E.Element('graph', id='FloodLens-GRD')
    E.SubElement(root, 'version').text = '1.0'
    previous = None
    def node(name, operator, params):
        nonlocal previous
        n = E.SubElement(root, 'node', id=name)
        E.SubElement(n, 'operator').text = operator
        sources = E.SubElement(n, 'sources')
        if previous:
            E.SubElement(sources, 'sourceProduct', refid=previous)
        p = E.SubElement(n, 'parameters', {'class':'com.bc.ceres.binding.dom.XppDomElement'})
        for key, value in params.items():
            E.SubElement(p, key).text = str(value)
        previous = name
    node('Read', 'Read', {'file': str(source)})
    node('Orbit', 'Apply-Orbit-File', {'orbitType':'Sentinel Precise (Auto Download)', 'continueOnFail':'false'})
    if not noise_corrected:
        node('Noise', 'ThermalNoiseRemoval', {'selectedPolarisations':'VV,VH', 'removeThermalNoise':'true'})
    node('BorderNoise', 'Remove-GRD-Border-Noise', {'selectedPolarisations':'VV,VH'})
    node('Calibration', 'Calibration', {'selectedPolarisations':'VV,VH', 'outputSigmaBand':'true', 'outputImageScaleInDb':'false'})
    node('Speckle', 'Speckle-Filter', {'filter':'Lee Sigma', 'windowSize':'7x7', 'targetWindowSizeStr':'3x3', 'sigmaStr':'0.9'})
    node('Terrain', 'Terrain-Correction', {'demName':'Copernicus 30m Global DEM',
         'demResamplingMethod':'BILINEAR_INTERPOLATION', 'imgResamplingMethod':'BILINEAR_INTERPOLATION',
         'pixelSpacingInMeter':'10.0', 'mapProjection':'EPSG:32645',
         'alignToStandardGrid':'true', 'standardGridOriginX':'0.0', 'standardGridOriginY':'0.0',
         'saveSelectedSourceBand':'true', 'saveLayoverShadowMask':'true',
         'saveLocalIncidenceAngle':'true', 'saveDEM':'true'})
    west,south,east,north = bbox
    polygon = f'POLYGON (({west} {south}, {east} {south}, {east} {north}, {west} {north}, {west} {south}))'
    # Crop after correction to avoid speckle/noise edge effects around the area.
    node('Subset', 'Subset', {'geoRegion':polygon, 'copyMetadata':'true'})
    node('Write', 'Write', {'file':str(target), 'formatName':'BEAM-DIMAP'})
    E.indent(root)
    return E.ElementTree(root)


def main():
    import zipfile
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=Path('data/case-study/pair-plan.json'))
    parser.add_argument('--downloads', type=Path, default=Path('data/case-study/raw/downloads.json'))
    parser.add_argument('--output', type=Path, default=Path('data/case-study/processed'))
    parser.add_argument('--gpt', type=Path, help='Full path to SNAP bin/gpt.exe')
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    downloads = json.loads(args.downloads.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for row in downloads:
        side = row['side']
        if row['product_id'] != plan['selected'][side]['id']:
            raise ValueError('Downloaded product differs from selected plan')
        archive = Path(row['archive'])
        with zipfile.ZipFile(archive) as z:
            annotations = [n for n in z.namelist() if Path(n).parent.name == 'annotation' and n.endswith('.xml')]
            flags = []
            for name in annotations:
                tree = E.fromstring(z.read(name))
                flags.extend((e.text or '').strip().lower() for e in tree.iter() if e.tag.split('}')[-1] == 'thermalNoiseCorrectionPerformed')
            if not flags or any(flag not in {'true','false'} for flag in flags):
                raise ValueError('Cannot determine thermal noise correction state from real annotations')
            if len(set(flags)) != 1:
                raise ValueError('Polarizations disagree on noise correction state')
        target = (args.output / f'{side}-sigma0.dim').resolve()
        path = args.output / f'{side}-graph.xml'
        graph(archive.resolve(), target, plan['bbox'], flags[0] == 'true').write(path, encoding='utf-8', xml_declaration=True)
        jobs.append({'side':side, 'graph':str(path.resolve()), 'target':str(target),
                     'thermal_noise_already_corrected':flags[0]=='true'})
    (args.output / 'processing-plan.json').write_text(json.dumps({'jobs':jobs,'crs':'EPSG:32645','resolution_m':10,
                'dem':'Copernicus 30m Global DEM','status':'graphs_generated_not_processed'}, indent=2))
    print(json.dumps(jobs, indent=2), flush=True)
    if args.run:
        gpt = str(args.gpt) if args.gpt else shutil.which('gpt')
        if not gpt or not Path(gpt).is_file():
            raise SystemExit('SNAP GPT is not installed/found. Install SNAP with Microwave Toolbox and provide --gpt PATH.')
        for job in jobs:
            if Path(job['target']).exists():
                raise ValueError('Processed output already exists; use a new destination')
            userdir = str((args.output / 'snap-user').resolve())
            Path(userdir).mkdir(parents=True, exist_ok=True)
            subprocess.run([gpt, f'-J-Dsnap.userdir={userdir}', job['graph'], '-c', '6G', '-q', '4'], check=True)


if __name__ == '__main__':
    main()
