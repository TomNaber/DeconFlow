"""Build the same validated processing parameters from live or restored values."""
import math

from source.median_kernels import kernel_label
from source.psf_session import memory_argument
from source.scene_io import OUTPUT_FORMATS


class ProcessingSettings:
    def __init__(self, schema, state):
        self.schema = schema
        self.fields = state["fields"]
        self.auto = state["auto"]
        self.preferences = state["preferences"]
        self.definitions = state["definitions"]
        self.default_regularization = state["regularization"]
        self.active_channels = [dict(index=i, name=name) for i, name in enumerate(state["signature"])]
        self.source = state["source"]
        self.export = state["folder"].strip() if state["export"] else None

    def read_field(self,group,name):
        _,kind,label = self.schema[group][name]
        try:
            value = kind(self.fields[group][name])
            if kind is str:
                value = value.strip()
                if not value:
                    raise ValueError()
            elif kind in (int,float):
                if not math.isfinite(value) or value<0 or (value==0 and name not in ('IMAGING_DEPTH_UM','RLTV_REGULARIZATION')):
                    raise ValueError()
            if name in ('PSF_SIZE_Z','PSF_SIZE_XY','OVERSAMPLE_FACTOR') and value % 2 == 0:
                raise ValueError()
            return value
        except (ValueError,TypeError):
            if name in ('PSF_SIZE_Z','PSF_SIZE_XY','OVERSAMPLE_FACTOR'):
                raise ValueError(f'Enter a positive odd whole number for {label}.') from None
            raise ValueError(f'Enter a valid value for {label}.') from None

    def generator_settings(self):
        if not self.active_channels:
            raise ValueError('Select a Z-stack with readable channel metadata.')
        settings = {name:self.read_field('PSF generation',name) for name in self.fields['PSF generation']}
        settings['SCAN_DIRECTION'] = settings['SCAN_DIRECTION'].lower()
        if settings['SCAN_DIRECTION'] not in ('up','down'):
            raise ValueError('Select Up or Down for axial scan direction.')
        # Display scan direction in the input stack's reversed Z convention.
        settings['SCAN_DIRECTION'] = {'up':'down','down':'up'}[settings['SCAN_DIRECTION']]
        settings['CHANNELS'] = []
        for c in self.active_channels:
            definition = self.definitions[str(c['index'])]
            input_index = definition['input_index']
            if not self.preferences[str(input_index)].get('enabled',True):
                continue
            name = str(definition['name']).strip()
            try:
                excitation,emission = (float(definition[k]) for k in ('excitation_nm','emission_nm'))
                if not name or not all(math.isfinite(v) and v>0 for v in (excitation,emission)):
                    raise ValueError()
            except (ValueError,TypeError):
                raise ValueError(f"Enter a channel name and positive wavelengths for C{input_index+1}.") from None
            settings['CHANNELS'].append(dict(index=input_index,name=name,excitation_nm=excitation,emission_nm=emission))
        if not settings['CHANNELS']:
            raise ValueError('Select at least one input channel.')
        settings['CHANNELS'].sort(key=lambda channel:channel['index'])
        return settings

    def enabled_indices(self):
        return [c['index'] for c in self.active_channels if self.preferences[str(c['index'])].get('enabled',True)]

    def processing_indices(self):
        return [c['index'] for c in self.active_channels
                if self.preferences[str(c['index'])].get('enabled',True)
                or self.preferences[str(c['index'])].get('post_enabled',False)]

    def deconvolution_settings(self,indices,batch=False):
        names = list(self.fields['Deconvolution']) if batch else ['FIJI_MEMORY','RLTV_NON_CIRCULANT']
        settings = {name:self.read_field('Deconvolution',name) for name in names}
        settings['FIJI_MEMORY'] = memory_argument(settings['FIJI_MEMORY'])
        if not indices and not batch:
            raise ValueError('Select at least one input channel.')
        settings.update(POST_PROCESSING=True,CHANNEL_INDICES=list(indices),CHANNEL_ITERATIONS={},CHANNEL_REGULARIZATION={},
                        RLTV_REGULARIZATION=self.default_regularization,OUTPUT_CHANNEL_NAMES={},CHANNEL_POST_PROCESSING={})
        if batch:
            settings.pop('OUTPUT_CHANNEL_NAMES')
            settings['CHANNEL_EDITS'] = {}
            defaults = []
            for axis in ('Z_STEP_UM','XY_PIXEL_SIZE_UM','XY_PIXEL_SIZE_UM'):
                value = self.fields['PSF generation'][axis]
                defaults.append(float(value) if value and not self.auto[axis] else None)
            settings['SPACING_FALLBACK'] = defaults
        for index in indices:
            pref = self.preferences[str(index)]
            try:
                iterations = int(pref.get('iterations',20)) if pref.get('enabled',True) else 20
                if iterations<1:
                    raise ValueError()
            except (ValueError,TypeError):
                raise ValueError(f'Enter positive whole-number iterations for C{index+1}.') from None
            try:
                regularization = float(pref.get('regularization',self.default_regularization)) if pref.get('enabled',True) else self.default_regularization
                if not math.isfinite(regularization) or regularization<0:
                    raise ValueError()
            except (ValueError,TypeError):
                raise ValueError(f'Enter non-negative regularization for C{index+1}.') from None
            settings['CHANNEL_REGULARIZATION'][str(index)] = regularization
            name = pref['name'].strip()
            method = pref.get('post_filter','None')
            if not pref.get('post_enabled',method!='None'):
                method = 'None'
            kernel = kernel_label(pref.get('post_kernel','3x3x1'))
            if method not in ('None','Median filter','Gaussian filter','Bilateral filter'):
                raise ValueError(f'Select a valid filter and kernel for C{index+1}.')
            post = dict(filter=method,kernel=kernel)
            if method in ('Gaussian filter','Bilateral filter'):
                sigma_pixels = min(10,max(.25,float(pref.get('post_sigma_pixels',1.0))))
                if not math.isfinite(sigma_pixels) or not .249999999999<=sigma_pixels<=10.000000001:
                    raise ValueError(f'Filter width must be between 0.25 and 10 XY pixels for C{index+1}.')
                xy = self.read_field('PSF generation','XY_PIXEL_SIZE_UM')
                post.update(sigma_um=sigma_pixels*xy,xy_pixel_size_um=xy)
                if method=='Bilateral filter':
                    sigma_intensity = float(pref.get('post_sigma_intensity',1000.0))
                    if not math.isfinite(sigma_intensity) or sigma_intensity<=0:
                        raise ValueError(f'Bilateral intensity tolerance must be positive for C{index+1}.')
                    post['sigma_intensity'] = sigma_intensity
            settings['CHANNEL_POST_PROCESSING'][str(index)] = post
            if not name:
                name = next(c['name'] for c in self.active_channels if c['index']==index)
            settings['CHANNEL_ITERATIONS'][str(index)] = iterations
            if batch:
                edit = {'name':name} if pref['name'].strip() else {}
                if pref['color']!='Original':
                    edit['color'] = pref['color']
                settings['CHANNEL_EDITS'][str(index)] = edit
            else:
                settings['OUTPUT_CHANNEL_NAMES'][str(index)] = name
        return settings

    def batch_request(self, inputs, external, discovery_errors):
        if not inputs:
            raise ValueError("Check at least one Z-stack to process.")
        indices = self.processing_indices()
        enabled = self.enabled_indices()
        generator = self.generator_settings() if self.source == "internal" and enabled else None
        if generator and self.export == "":
            raise ValueError("Select a folder for exporting generated PSFs.")
        if self.source == "external" and any(not external.get(i) for i in enabled):
            raise ValueError("Select a PSF for each enabled channel.")
        settings = self.deconvolution_settings(indices, batch=True)
        if settings["OUTPUT_FORMAT"] not in OUTPUT_FORMATS:
            raise ValueError("Select a valid output format.")
        settings.update(INPUT_FILES=inputs, DISCOVERY_ERRORS=discovery_errors,
                        PSF_SOURCE="internal" if generator else "external",
                        PSF_GENERATION_PARAMETERS=generator)
        return dict(kind="batch", single=False, generator=generator, settings=settings,
                    indices=indices, enabled=enabled, external=external,
                    export=self.export if generator else None)
