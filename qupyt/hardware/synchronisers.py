# pylint: disable=logging-format-interpolation
# pylint: disable=logging-not-lazy
"""
Handle AWG input and output.
"""

from __future__ import annotations
import logging
import pickle
from time import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Tuple, List, Union
from pathlib import Path
import sys
import ctypes as ct

import yaml
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from termcolor import colored

from qupyt.set_up import get_seq_dir
from qupyt.pulse_sequences.SequenceDesigner import (
    PulseSequenceYaml,
    parse_awg_flag,
    PulseBlasterSequence,
)
from pulsestreamer import PulseStreamer
from pulsestreamer import findPulseStreamers
from pulsestreamer import TriggerStart, TriggerRearm
from pulsestreamer import Sequence, OutputState
from qupyt.hardware.visa_handler import VisaObject
from qupyt import set_up
from qupyt.mixins import ConfigurationMixin, UpdateConfigurationType, PulseSequenceError

try:
    import qupyt.hardware.wrappers.spinapi_adapted as spapi
except (ImportError, NameError):
    spapi = None
    logging.warning(
        "Could not load spinapi library".ljust(65, ".")
        + "[failed]\nIf you are not using a Pulse Streamer you do not need this!"
    )


def _validate_synchroniser_sequence_mode(
    sequence_instructions: Dict[str, Any],
    device_type: str,
    supported_modes: tuple[str, ...],
) -> str:
    """Reject sequence upload modes unsupported by the selected synchroniser.

    awg_sequence_mode is not part of the logical pulse program. It only
    describes how TekAWG should upload that pulse program. Non-AWG devices
    reject unsupported modes explicitly so a Tek-only YAML option is not
    silently ignored.
    """

    mode = str(sequence_instructions.get("awg_sequence_mode", "flat"))
    if mode not in supported_modes:
        message = (
            f"awg_sequence_mode: {mode} is not supported by {device_type}. "
            f"Supported modes for {device_type}: {', '.join(supported_modes)}."
        )
        logging.error(message)
        raise ValueError(message)
    logging.info(
        "%s accepted awg_sequence_mode=%s", device_type, mode
    )
    return mode


def _validate_awg_limit(value: Any, key: str, device_type: str) -> int:
    """Validate an AWG hardware limit from synchroniser.config.

    Defaults are assigned in the synchroniser __init__; this helper is only
    called when the YAML provides an override for another AWG model.
    """

    try:
        limit = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{key} must be an integer AWG limit for {device_type}, got {value!r}."
        ) from exc
    if limit <= 0:
        raise ValueError(
            f"{key} must be a positive AWG limit for {device_type}, got {limit}."
        )
    logging.info("%s configured %s=%s", device_type, key, limit)
    return limit


class SynchroniserFactory:
    """
    Synchroniser Factory responsible for creating and returning an instance of the
    requested synchroniser. All synchronisers created from this factory will adhere to
    an interface specified in :class:`Synchroniser`. This ensures, that all synchronisers
    can be used interchangeably in the measurement code.

    Methods:
        - :meth:`create_synchroniser`: This method creates the appropriate synchroniser
          instance and configures it. **Note for non programmers**: create_synchroniser
          is a static method. This means you don't have to create a class
          instance to call it.

    Example:
        >>> cam = SynchroniserFactory.create_synchroniser('TekAWG', {'address': 'TCPIP::ipaddress::INSTR'}, {'LASER': 1, 'READ': 2})
    """

    @staticmethod
    def create_synchroniser(
        sync_type: str, configuration: Dict[str, Any], channel_mapping: Dict[str, Any]
    ) -> Synchroniser:
        """
        :param sync_type: Synchroniser model identifier e.g. 'TekAWG'.
         Current models include: SwabInstPS, TekAWG, MockSynchroniser, PulseBlaster.
        :type sync_type: string
        :param configuration: configuration parameters for the synchroniser.
         Provided parameters need to match those available for the synchroniser.
         Please check the specific synchronisers for more information.
        :type configuration: dict
        :param channel_mapping: Matches channel descriptors to ports on the device.
        :type channel_mapping: dict
        :return: Instance of the requested synchroniser.
        :rtype: Synchroniser
        :raises ValueError:
        """
        if sync_type == "SwabInstPS":
            return PStreamer(configuration, channel_mapping)
        if sync_type == "TekAWG":
            return AWGenerator(configuration, channel_mapping)
        if sync_type == "MockSynchroniser":
            return MockGenerator(configuration, channel_mapping)
        if sync_type == "PulseBlaster":
            return PulseBlaster(configuration, channel_mapping)
        raise ValueError(f"Unknown synchroniser type {sync_type}")


class Synchroniser(ABC, ConfigurationMixin):
    """Abstract Base Class for all synchronisers. All synchronisers implemented in QuPyt
    should inherit from this class. This helps ensure compliance with the
    synchroniser API.

    Synchronisers handle the interplay of all other devices during
    one measurement step. To do this they need a pulse sequence they are
    supposed to play during the measurement. This pulse sequence is read
    from a yaml file from its default location
    (~/.qupyt/sequences/sequence_0.yaml). The specifics of how a pulse sequence
    is played depends on the synchroniser (Tektronix AWG, PulseStreamer, ...)
    and have to be dealt with in the implementation of this class for the
    synchroniser in question.

    **Note**: The attributes listed below are never explicitly set by the user.
    Please use the ``configuration`` constructor argument to configure the sensor.

    Arguments:
        - **configuration** (dict): Configuration dictionary. Keys will be used
          to select setter methods from an attribute map dicionary to set
          associated values.

          Possible configuration values:
            - **address** (str): Address used to open a connection to the device.
              For VISA devices this could for example be: "TCPIP::<idaddress>::INSTR".

          Concrete sensor classes may have additional configuration values.
    """

    attribute_map: UpdateConfigurationType

    def __init__(self) -> None:
        self.address: str
        self.attribute_map = {
            "address": self._set_address,
        }

    def _set_address(self, address: str) -> None:
        self.address = address

    @abstractmethod
    def load_sequence(self, ps_yaml_file: Path) -> None:
        """
        Load the YAML formatted pulse sequence from its default location
        (see above), and parse it to the specifics of the synchroniser. Finally
        it uploads the instructions to the hardware.
        """

    @abstractmethod
    def run(self) -> None:
        """
        Activates all output channels on the devices and starts playing.
        This command does not yet start the measurement sequence. Sometimes
        this step is needed to avoid slow ramp up times and undesired pulses
        some synchronisers emit when they first start.
        For some sychronisers this step is unecessary. However, it still needs
        to be implemented for compatibility reasons.
        """

    @abstractmethod
    def open(self) -> None:
        """
        Establishes the connection to the :class:`Synchroniser` and
        runs configuration.
        """

    @abstractmethod
    def trigger(self) -> None:
        """
        Sends a command to the synchroniser to play the measurement sequence
        once. Note that this may include however many readouts or repetitions
        as desired per measurement burst.
        """

    @abstractmethod
    def stop(self) -> None:
        """
        Deactivates all outputs of the synchroniser. An stops the
        execution of the pulse sequence.
        """

    @abstractmethod
    def close(self) -> None:
        """
        Closes the connection to the synchroniser.
        """


class AWGenerator(VisaObject, Synchroniser):
    """
    Synchroniser implementation for Tektronix AWGs.

    Flat mode preserves the existing Tek AWG behavior. repeated_child mode uses
    Tek AWG70000-series sequence-asset SCPI and was tested on AWG70001B.
    """

    @dataclass(frozen=True)
    class AWGSequenceStep:
        """One expanded logical AWG sequencer step.

        Repeated-child compression must compare all hardware-visible state, not just
        waveform names; repeat counts and flag states are part of the timing contract.
        """

        waveform: str
        repeat: int
        flags: tuple[str, ...]

    def __init__(
        self, configuration: Dict[str, Any], channel_mapping: Dict[str, Any]
    ) -> None:
        self.device_type: str = "TekAWG"
        self.samprate: float = 5e9
        self.channel_mapping = channel_mapping
        self.flag_channels = self._extract_flags(channel_mapping)

        self.wavenames: list[str]
        self.seqrepeats: list[int]
        self.waveform_block: np.ndarray
        self.sequence_options: Dict[str, Any] = {}
        self.analog_amplitude: float = 1.0
        self.marker_amplitude: float = 1.75
        self.dac_resolution: int = 12
        self.channels: list[int] = [1, 2]
        self.marker_channels: list[int] = [1, 2, 3, 4]
        self.awg_max_sequence_steps: int = 16_384
        self.awg_max_step_repeat: int = 1_048_576

        Synchroniser.__init__(self)
        self.attribute_map["device_type"] = self._set_device_type
        self.attribute_map["sampling_rate"] = self._set_sampling_rate_attribute
        self.attribute_map["channels"] = self._set_channels_attribute
        self.attribute_map["awg_max_sequence_steps"] = (
            self._set_awg_max_sequence_steps
        )
        self.attribute_map["awg_max_step_repeat"] = self._set_awg_max_step_repeat
        if configuration is not None:
            self._update_from_configuration(configuration)
        VisaObject.__init__(self, self.address, self.device_type)
        self.instance.timeout = 20000
        self._limit_channels_to_available_outputs()

    def _extract_flags(self, channel_mapping: Dict[str, Union[int, str]]) -> list[str]:
        selectors = []
        for value in channel_mapping.values():
            if isinstance(value, int):
                continue
            # Validate syntax here; active channels are configured afterwards.
            parse_awg_flag(value, [1, 2])
            if value not in selectors:
                selectors.append(value)
        return selectors

    def _validate_flag_channels(self) -> None:
        for selector in self.flag_channels:
            parse_awg_flag(selector, self.channels)

    def open(self) -> None:
        self._limit_channels_to_available_outputs()
        self._configure()

    def close(self) -> None:
        """Passing"""

    def run(self) -> None:
        self.instance.write("awgcontrol:run:immediate")
        logging.info("Turned on AWG output to RUN immediate".ljust(
            65, ".") + "[done]")
        self.opc_wait()

    def stop(self) -> None:
        self.instance.write("awgcontrol:stop:immediate")
        logging.info("Turned on AWG output to STOP immediate".ljust(
            65, ".") + "[done]")
        self.opc_wait()

    def trigger(self) -> None:
        self.instance.write("trigger:immediate atrigger")
        logging.info("Sent trigger to AWG".ljust(65, ".") + "[done]")

    def load_sequence(self, ps_yaml_file: str = "sequence_0.yaml") -> None:
        self._limit_channels_to_available_outputs()
        self._validate_flag_channels()
        self.stop()
        self.instance.write("*CLS")
        self._clear_awg()
        self.sequence_options = self._load_awg_sequence_options(ps_yaml_file)
        sequence_translator = PulseSequenceYaml(
            self.channel_mapping, self.channels, samprate=self.samprate, yaml_file = ps_yaml_file)
        sequence_translator.translate_yaml_to_numeric_instructions()
        self._load_sequence_block(get_seq_dir() / "sequence.npz")
        self._get_logical_awg_steps()  # Validate cached flag metadata before upload.
        self._upload_waveforms()
        self._raise_on_awg_errors("waveform upload")
        self._sequence("autoseq", nongatereps=1)
        self._raise_on_awg_errors("sequencer construction")
        logging.info(
            "Loaded and sequenced current pulse sequence".ljust(
                65, ".") + "[done]"
        )
        self.opc_wait()

    def _configure(self) -> None:
        self._set_sampling_rate()
        for channel in self.channels:
            self._set_daq_resolution(channel, self.dac_resolution)
            self._set_analog_amplitude(channel, self.analog_amplitude)
            self._set_output_on(channel)
            for marker in self.marker_channels:
                self._set_marker_amplitude(
                    channel, marker, self.marker_amplitude)
        print("\nConfiguring AWG".ljust(65, ".") + colored(" [done]", "green"))

    def _upload_waveform(self, wavename: str, waveform: np.ndarray) -> None:
        self.instance.write('wlist:waveform:delete "' + wavename + '"')
        self.instance.write(
            'wlist:waveform:new "' + wavename +
            '",' + str(waveform.shape[1]) + ",real"
        )
        self.instance.write_binary_values(
            'wlist:waveform:data "' + wavename + '",', waveform[0, :]
        )
        self.instance.write_binary_values(
            'wlist:waveform:marker:data "' + wavename + '",',
            waveform.astype(np.uint8)[1, :],
            datatype="B",
        )
        logging.info(f"Uploaded waveform {wavename}".ljust(65, ".") + "[done]")
        self.opc_wait()

    def _sequence(self, seqname: str, nongatereps: int = 1) -> None:
        mode = self._get_awg_sequence_mode()
        logical_steps = self._get_logical_awg_steps()
        if mode == "flat":
            self._sequence_flat(seqname, logical_steps, nongatereps=nongatereps)
            return
        if mode == "repeated_child":
            self._raise_if_repeated_child_is_unverified_model()
            self._sequence_repeated_child(
                seqname, logical_steps, nongatereps=nongatereps
            )
            return
        raise ValueError(
            f"Unsupported awg_sequence_mode: {mode!r}. Supported values are "
            "'flat' and 'repeated_child'."
        )

    def _sequence_flat(
        self, seqname: str, logical_steps: list[AWGenerator.AWGSequenceStep], nongatereps: int = 1
    ) -> None:
        if len(logical_steps) > self.awg_max_sequence_steps:
            raise ValueError(
                f"Expanded AWG sequence has {len(logical_steps)} steps, exceeding "
                f"the configured AWG limit of {self.awg_max_sequence_steps}. Enable "
                "awg_sequence_mode: repeated_child or reduce the sequence."
        )
        summary = f"Tek AWG sequence mode: flat\nLogical steps: {len(logical_steps)}"
        print(summary)
        logging.info("Tek AWG sequence mode: flat; logical_steps=%s", len(logical_steps))
        print("Setting up sequencer".ljust(65, "."), end="")
        # AWG70K sequence assets have one or more tracks. Each active AWG output
        # is assigned one track of the same sequence asset via SOURCE:CASS.
        tracks = len(self.channels)
        self.instance.write(f'slist:sequence:delete "sub"')
        self.instance.write(f'slist:sequence:new "sub",{len(logical_steps)},{tracks}')
        self.instance.write(f'slist:sequence:event:jtiming "sub", immediate')
        for i, step in enumerate(logical_steps, start=1):
            for track, channel in enumerate(self.channels, start=1):
                self._configure_waveform_step(
                    "sub", i, step, channel, track
                )

        self.instance.write(f'slist:sequence:delete "{seqname}"')
        self.instance.write(f'slist:sequence:new "{seqname}",2,{tracks}')
        self.instance.write(f'slist:sequence:step2:goto "{seqname}",first')
        self.instance.write(f'slist:sequence:event:jtiming "{seqname}", immediate')

        # for gating pulse
        self.instance.write(f'slist:sequence:step1:goto "{seqname}", first')
        self.instance.write(f'slist:sequence:step1:ejinput "{seqname}", ATR')
        self.instance.write(f'slist:sequence:step1:ejump "{seqname}", 2')
        for track, channel in enumerate(self.channels, start=1):
            self.instance.write(
                f'slist:sequence:step1:tasset{track}:waveform "{seqname}","{self.wavenames[0]}_{channel}"'
            )

        # for actual seq
        self.instance.write(
            f'slist:sequence:step2:rcount "{seqname}", {nongatereps}'
        )
        for track in range(1, tracks + 1):
            self.instance.write(f'SLIS:SEQ:STEP2:TASS{track}:SEQ "{seqname}","sub"')

        for track, channel in enumerate(self.channels, start=1):
            self.instance.write(
                f'SOURCE{channel}:CASS:SEQUENCE "{seqname}",{track}'
            )
        self.opc_wait()
        print(colored(" [done]", "green"))

    def _sequence_repeated_child(
        self, seqname: str, logical_steps: list[AWGenerator.AWGSequenceStep], nongatereps: int = 1
    ) -> None:
        # This parent/child sequencer upload uses Tek AWG70000-series SCPI and
        # was tested on TEKTRONIX AWG70001B firmware FV:8.1.0266.0. Similar Tek
        # models should be verified before enabling repeated_child in the lab.
        prefix, child, repetitions, suffix = self._validate_repeated_child_region(
            logical_steps
        )
        compact_body_steps = len(prefix) + 1 + len(suffix)
        top_level_steps = 1 + compact_body_steps
        summary = (
            "Tek AWG sequence mode: repeated_child\n"
            f"Expanded logical steps: {len(logical_steps)}\n"
            f"Prefix steps: {len(prefix)}\n"
            f"Child steps: {len(child)}\n"
            f"Child repetitions: {repetitions}\n"
            f"Suffix steps: {len(suffix)}\n"
            f"Compact measurement steps: {compact_body_steps}\n"
            f"Top-level steps: {top_level_steps}\n"
            f"Unique waveforms: {len(set(self.wavenames))}"
        )
        print(summary)
        logging.info(
            "Tek AWG sequence mode: repeated_child; expanded_logical_steps=%s; "
            "prefix_steps=%s; child_steps=%s; child_repetitions=%s; "
            "suffix_steps=%s; compact_measurement_steps=%s; top_level_steps=%s; "
            "unique_waveforms=%s",
            len(logical_steps),
            len(prefix),
            len(child),
            repetitions,
            len(suffix),
            compact_body_steps,
            top_level_steps,
            len(set(self.wavenames)),
        )
        print("Setting up sequencer".ljust(65, "."), end="")
        # Keep waveform memory unchanged: the child is a sequence asset that
        # references already-uploaded waveforms, not a concatenated waveform.
        tracks = len(self.channels)
        child_sequence = "child"
        top_sequence = seqname

        self.instance.write(f'slist:sequence:delete "{child_sequence}"')
        self.instance.write(
            f'slist:sequence:new "{child_sequence}",{len(child)},{tracks}'
        )
        self.instance.write(
            f'slist:sequence:event:jtiming "{child_sequence}", immediate'
        )
        for step_index, step in enumerate(child, start=1):
            for track, channel in enumerate(self.channels, start=1):
                self._configure_waveform_step(
                    child_sequence,
                    step_index,
                    step,
                    channel,
                    track,
                )

        self.instance.write(f'slist:sequence:delete "{top_sequence}"')
        self.instance.write(
            f'slist:sequence:new "{top_sequence}",{top_level_steps},{tracks}'
        )
        self.instance.write(
            f'slist:sequence:event:jtiming "{top_sequence}", immediate'
        )
        self.instance.write(f'slist:sequence:step1:goto "{top_sequence}", first')
        self.instance.write(f'slist:sequence:step1:ejinput "{top_sequence}", ATR')
        self.instance.write(f'slist:sequence:step1:ejump "{top_sequence}", 2')
        for track, channel in enumerate(self.channels, start=1):
            self.instance.write(
                f'slist:sequence:step1:tasset{track}:waveform "{top_sequence}","{self.wavenames[0]}_{channel}"'
            )

        body_step = 2
        # The top-level sequence preserves the existing trigger-wait step and
        # then runs prefix + repeated child + suffix directly. Avoiding
        # wrapper -> body -> child nesting keeps this compatible with AWG70000B.
        for step in prefix:
            for track, channel in enumerate(self.channels, start=1):
                self._configure_waveform_step(
                    top_sequence, body_step, step, channel, track
                )
            body_step += 1
        self.instance.write(
            f'slist:sequence:step{body_step}:rcount "{top_sequence}",{repetitions}'
        )
        for track in range(1, tracks + 1):
            self.instance.write(
                f'SLIS:SEQ:STEP{body_step}:TASS{track}:SEQ "{top_sequence}","{child_sequence}"'
            )
        body_step += 1
        for step in suffix:
            for track, channel in enumerate(self.channels, start=1):
                self._configure_waveform_step(
                    top_sequence, body_step, step, channel, track
                )
            body_step += 1
        self.instance.write(
            f'slist:sequence:step{top_level_steps}:goto "{top_sequence}", first'
        )
        for track, channel in enumerate(self.channels, start=1):
            self.instance.write(
                f'SOURCE{channel}:CASS:SEQUENCE "{top_sequence}",{track}'
            )
        self.opc_wait()
        print(colored(" [done]", "green"))

    def _configure_waveform_step(
        self,
        sequence_name: str,
        step_number: int,
        step: AWGenerator.AWGSequenceStep,
        channel: int,
        track: int,
    ) -> None:
        self.instance.write(
            f'slist:sequence:step{step_number}:rcount "{sequence_name}",{step.repeat}'
        )
        self.instance.write(
            f'slist:sequence:step{step_number}:tasset{track}:waveform "{sequence_name}","{step.waveform}_{channel}"'
        )
        # Resolve physical channels to tracks through the configured ordering.
        # Combine overlapping legacy/qualified selectors before writing each flag.
        targeted_flags = {
            flag for selector in self.flag_channels
            for flag, source in [parse_awg_flag(selector, self.channels)]
            if source is None or source == channel
        }
        present_flags = {
            flag for selector in step.flags
            for flag, source in [parse_awg_flag(selector, self.channels)]
            if source is None or source == channel
        }
        for flag in sorted(targeted_flags):
            flag_value = "HIGH" if flag in present_flags else "LOW"
            self.instance.write(
                f'slist:sequence:step{step_number}:tflag{track}:{flag}flag "{sequence_name}",{flag_value}'
            )

    def _get_awg_sequence_mode(self) -> str:
        return str(self.sequence_options.get("awg_sequence_mode", "flat"))

    def _get_logical_awg_steps(self) -> list[AWGenerator.AWGSequenceStep]:
        if len(self.wavenames) != len(self.seqrepeats):
            raise ValueError(
                "Tek AWG sequence metadata mismatch: "
                f"{len(self.wavenames)} waveform names but "
                f"{len(self.seqrepeats)} repeat counts."
            )
        self._validate_flag_channels()
        for selectors in self.flag_values.values():
            for selector in selectors:
                parse_awg_flag(selector, self.channels)
        steps = []
        for wavename, repeat in zip(self.wavenames, self.seqrepeats):
            repeat = int(repeat)
            self._validate_awg_repeat_count(repeat, f"step {len(steps) + 1}")
            steps.append(
                AWGenerator.AWGSequenceStep(
                    waveform=str(wavename),
                    repeat=repeat,
                    flags=tuple(sorted(self.flag_values.get(wavename, []))),
                )
            )
        return steps

    def _validate_awg_repeat_count(self, repeat: int, context: str) -> None:
        if repeat <= 0:
            raise ValueError(f"Tek AWG {context} repeat count must be positive.")
        if repeat > self.awg_max_step_repeat:
            raise ValueError(
                f"Tek AWG {context} repeat count {repeat} exceeds the "
                f"configured AWG limit of {self.awg_max_step_repeat}."
            )

    def _validate_repeated_child_region(
        self, steps: list[AWGenerator.AWGSequenceStep]
    ) -> tuple[list[AWGenerator.AWGSequenceStep], list[AWGenerator.AWGSequenceStep], int, list[AWGenerator.AWGSequenceStep]]:
        config = self.sequence_options.get("awg_repeated_child", {})
        if not isinstance(config, dict):
            raise ValueError(
                "awg_repeated_child must be a mapping with prefix_steps, "
                "child_steps, and optionally repetitions."
            )
        try:
            prefix_steps = int(config.get("prefix_steps", 0))
            child_steps = int(config["child_steps"])
        except KeyError as exc:
            raise ValueError(
                "awg_repeated_child requires child_steps for repeated_child mode."
            ) from exc
        repetitions_config = config.get("repetitions")
        if prefix_steps < 0:
            raise ValueError(
                f"awg_repeated_child prefix_steps must be >= 0, got {prefix_steps}."
            )
        if child_steps <= 0:
            raise ValueError(
                f"awg_repeated_child child_steps must be > 0, got {child_steps}."
            )
        if child_steps > self.awg_max_sequence_steps:
            raise ValueError(
                f"Repeated child sequence has {child_steps} steps, exceeding "
                f"the configured AWG limit of {self.awg_max_sequence_steps}."
            )
        if prefix_steps + child_steps > len(steps):
            raise ValueError(
                "awg_repeated_child prefix_steps + child_steps exceeds the "
                f"logical sequence length: {prefix_steps} + {child_steps} > "
                f"{len(steps)}."
            )
        child = steps[prefix_steps : prefix_steps + child_steps]
        if repetitions_config is None:
            repetitions = self._infer_child_repetitions(steps, prefix_steps, child)
        else:
            repetitions = int(repetitions_config)
            if repetitions <= 0:
                raise ValueError(
                    "awg_repeated_child repetitions must be > 0, got "
                    f"{repetitions}."
                )
            expected_end = prefix_steps + repetitions * child_steps
            if expected_end > len(steps):
                available_steps = len(steps) - prefix_steps
                max_complete_repetitions = available_steps // child_steps
                raise ValueError(
                    "awg_repeated_child does not match the expanded logical "
                    "sequence. The configured repeated region would end after "
                    f"{prefix_steps} + {repetitions} * {child_steps} = "
                    f"{expected_end} steps, but the generated sequence has only "
                    f"{len(steps)} steps. After the {prefix_steps} prefix steps, "
                    f"only {available_steps} steps remain, which can contain at "
                    f"most {max_complete_repetitions} complete child repetitions "
                    f"of {child_steps} steps. Check that n_meas/repetitions and "
                    "len(cycle_order)/child_steps are calculated from the same "
                    "sequence that is written to sequencing_order."
                )
            for repetition_index in range(repetitions):
                start = prefix_steps + repetition_index * child_steps
                current_child = steps[start : start + child_steps]
                if current_child != child:
                    raise ValueError(
                        "Repeated child block mismatch at repetition "
                        f"{repetition_index + 1}. Waveform names, repeat counts, "
                        "and flags must match exactly for repeated_child mode."
                    )
        self._validate_awg_repeat_count(repetitions, "child-sequence parent")
        suffix_start = prefix_steps + repetitions * child_steps
        suffix = steps[suffix_start:]
        compact_body_steps = prefix_steps + 1 + len(suffix)
        if compact_body_steps > self.awg_max_sequence_steps:
            raise ValueError(
                f"Compact AWG parent/body sequence has {compact_body_steps} steps, "
                f"exceeding the configured AWG limit of {self.awg_max_sequence_steps}."
            )
        return steps[:prefix_steps], child, repetitions, suffix

    def _infer_child_repetitions(
        self, steps: list[AWGenerator.AWGSequenceStep], prefix_steps: int, child: list[AWGenerator.AWGSequenceStep]
    ) -> int:
        child_steps = len(child)
        repetitions = 0
        start = prefix_steps
        while steps[start : start + child_steps] == child:
            repetitions += 1
            start += child_steps
        if repetitions < 2:
            raise ValueError(
                "Could not infer awg_repeated_child repetitions: at least two "
                "identical child occurrences are required."
            )
        return repetitions

    def _load_awg_sequence_options(self, ps_yaml_file: Path) -> Dict[str, Any]:
        yaml_file = Path(ps_yaml_file)
        if not yaml_file.is_absolute():
            yaml_file = get_seq_dir() / yaml_file
        with open(yaml_file, "r", encoding="utf-8") as file:
            sequence_instructions = yaml.safe_load(file)
        return {
            key: sequence_instructions[key]
            for key in ("awg_sequence_mode", "awg_repeated_child")
            if key in sequence_instructions
        }

    def _read_awg_errors(self) -> list[str]:
        errors = []
        while True:
            response = str(self.instance.query("SYSTEM:ERROR?")).strip()
            code_text, _, message = response.partition(",")
            try:
                code = int(code_text)
            except ValueError:
                errors.append(response)
                break
            if code == 0:
                break
            errors.append(f"{code},{message}".rstrip(","))
        return errors

    def _raise_on_awg_errors(self, context: str) -> None:
        errors = self._read_awg_errors()
        if errors:
            raise RuntimeError(
                f"Tektronix AWG reported errors during {context}: "
                + "; ".join(errors)
            )

    def _load_sequence_block(self, seqname: Path) -> None:
        block = np.load(seqname)
        self.waveform_block = block["arr_0"]
        self.seqrepeats = list(block["arr_1"])
        self.wavenames = list(block["arr_2"])
        self.flag_values = pickle.loads(block["arr_5"])
        logging.info("loaded wave sequence from file".ljust(
            65, ".") + f"{seqname}")

    def _clear_awg(self) -> None:
        self.instance.write("slist:sequence:delete all")
        self.instance.write("wlist:waveform:delete all")
        logging.info("Clear all AWG slist and wlist".ljust(65, ".") + "[done]")
        self.opc_wait()

    def _upload_waveforms(self) -> None:
        time_1 = time()
        sorted_wavenames = sorted(set(self.wavenames))
        for i, wavename in tqdm(
            enumerate(sorted_wavenames),
            total=len(sorted_wavenames),
            ascii=True,
            desc="uploading waveforms",
        ):
            for channel_index, channel in enumerate(self.channels):
                self._upload_waveform(
                    f"{wavename}_{channel}",
                    self.waveform_block[i, channel_index *
                                        2: (channel_index * 2) + 2],
                )
                self.opc_wait()
        logging.info(
            f"Uploaded Tektronix AWG waveforms in {time() - time_1} seconds".ljust(
                65, "."
            )
            + "[done]"
        )

    def _set_output_on(self, channel: int) -> None:
        self.instance.write(f"outp{channel} on")
        logging.info(f"Set channel{channel} output to on".ljust(
            65, ".") + "[done]")

    def _set_daq_resolution(self, channel: int, dac_resolution: int) -> None:
        self.instance.write(f"source{channel}:dac:resolution {dac_resolution}")
        logging.info(
            f"Set AWG channel{channel} resolution to bit".ljust(65, ".")
            + "{dac_resolution}"
        )

    def _set_sampling_rate(self) -> None:
        self.instance.write(f"source:frequency {self.samprate}")
        logging.info("AWG sampling rate".ljust(65, ".") + f"{self.samprate}")
        self.opc_wait()

    def _set_marker_amplitude(
        self, channel: int, marker: int, voltage: float = 1.75
    ) -> None:
        self.instance.write(
            f"SOURCE{channel}:MARKER{marker}:VOLTAGE:LEVEL:IMMEDIATE:HIGH {voltage}"
        )
        self.opc_wait()
        logging.info(
            f"Set AWG channel{channel} marker{marker} to / V".ljust(65, ".")
            + f"{voltage}"
        )

    def _set_analog_amplitude(self, channel: int, amplitude: float = 1.0) -> None:
        # amplitude is given in fractions of the max amplitude.
        self.instance.write(
            f"source{channel}:voltage:level:immediate:amplitude {amplitude}"
        )
        self.opc_wait()
        logging.info(
            f"Set AWG channel{channel} analog amplitude to".ljust(65, ".")
            + f"{amplitude}"
        )

    def _set_device_type(self, device_type: str) -> None:
        self.device_type = device_type

    def _set_sampling_rate_attribute(self, sampling_rate: float) -> None:
        self.samprate = sampling_rate

    def _set_channels_attribute(self, channels: list[int]) -> None:
        self.channels = channels

    def _set_awg_max_sequence_steps(self, max_sequence_steps: int) -> None:
        self.awg_max_sequence_steps = _validate_awg_limit(
            max_sequence_steps,
            "awg_max_sequence_steps",
            "Tek AWG",
        )

    def _set_awg_max_step_repeat(self, max_step_repeat: int) -> None:
        self.awg_max_step_repeat = _validate_awg_limit(
            max_step_repeat,
            "awg_max_step_repeat",
            "Tek AWG",
        )

    def _limit_channels_to_available_outputs(self) -> None:
        try:
            identity = self._query_awg_identity()
        except Exception:
            return
        available_channels = self._detect_awg70000_available_channels(identity)
        if available_channels is None:
            return
        usable_channels = [
            channel for channel in self.channels if channel in available_channels
        ]
        if not usable_channels:
            raise ValueError(
                "Configured Tek AWG channels do not match the detected "
                f"AWG70000-series outputs. channels={self.channels}, "
                f"available_channels={available_channels}, idn={identity.strip()!r}."
            )
        if usable_channels != self.channels:
            message = (
                "Restricting Tek AWG channels to detected AWG70000-series "
                f"outputs: requested {self.channels}, available "
                f"{available_channels}, using {usable_channels}, "
                f"idn={identity.strip()!r}."
            )
            print(message)
            logging.warning(message)
            self.channels = usable_channels

    def _detect_awg70000_available_channels(self, identity: str) -> list[int] | None:
        """Return available output channels for known Tek AWG70000-series models.

        The AWG70001 is single-output, while AWG70002 models have two outputs.
        For unknown models, return None and leave the user-configured channels
        unchanged instead of guessing hardware capabilities.
        """

        if "AWG70001" in identity:
            return [1]
        if "AWG70002" in identity:
            return [1, 2]
        return None

    def _query_awg_identity(self) -> str:
        return str(self.instance.query("*IDN?"))

    def _raise_if_repeated_child_is_unverified_model(self) -> None:
        try:
            identity = self._query_awg_identity()
        except Exception:
            return
        if "AWG5202" in identity:
            message = (
                "awg_sequence_mode: repeated_child is not enabled for detected "
                f"AWG model {identity.strip()!r}. The current repeated_child "
                "SCPI path was tested on TEKTRONIX AWG70001B and uses "
                "AWG70000-series sequence asset/track commands. AWG5202 may be "
                "similar, but it must be verified with the programming manual "
                "or a hardware test before this guard is removed. Use flat mode "
                "on AWG5202 for now."
            )
            logging.error(message)
            raise ValueError(message)

    def plot_waveform(self, wavename: str) -> None:
        """
        Convenience function to query and plot the values that were previously
        uploaded to the AWG. This can be very usefull to verify, that
        the upload worked as expected.

        :param wavename: Identifier of the
         uploaded sequence block to query and plot.
        :type wavename: str
        """
        marker = self.instance.query_binary_values(
            'wlist:waveform:marker:data? "' + wavename + '"', datatype="B"
        )
        analog = self.instance.query_binary_values(
            'wlist:waveform:data? "' + wavename + '"'
        )
        markers = np.zeros((4, len(marker)))
        print(np.shape(markers), np.shape(analog))
        for i, mark in enumerate(marker):
            num = bin(mark)[2:]
            if not len(num) < 5:
                for j in range(1, 5):
                    try:
                        markers[-j, i] = int(num[-(j + 4)])
                    except Exception:
                        break

        plt.plot(np.asarray((analog)) * 0.5 + 4)
        plt.plot(markers[0, :] * 0.5 + 3)
        plt.plot(markers[1, :] * 0.5 + 2)
        plt.plot(markers[2, :] * 0.5 + 1)
        plt.plot(markers[3, :] * 0.5 + 0)
        plt.show()


class PStreamer(Synchroniser):
    def __init__(
        self, configuration: Dict[str, Any], channel_mapping: Dict[str, Any]
    ) -> None:
        super().__init__()
        self.channel_mapping = channel_mapping
        self._update_from_configuration(configuration)
        self.initial_configuration_dict = configuration
        if configuration["address"] == "None":
            self._find_pulse_streamers()

    def __repr__(self) -> str:
        return f"PStreamer(configuration: {self.initial_configuration_dict}, channel_mapping: {self.channel_mapping})"

    def __str__(self) -> str:
        return f"Synchronizer of type PStreamer(configuration: {self.initial_configuration_dict}, channel_mapping: {self.channel_mapping})"

    def _find_pulse_streamers(self) -> None:
        devices = findPulseStreamers()
        if devices:
            print("Detected PulseStreamer: ")
            print(devices)
            print("----------------------------------------------------\n")
            self.address = devices[0][0]
        else:
            print("No PulseStreamers found by autodetect.\n-------------------\n")
            logging.info("Pulse Streamer not found".ljust(
                65, ".") + "[failed]")

    def open(self) -> None:
        """
        Opens the connection with the given device of IP = ip_address.
        If an IP is not introduced -- search a device in the network.
        If an IP is introduced -- checks if correct and tries to connect.
        """
        # if no IP adress is provided, try to detect one:
        try:
            self.pulser = PulseStreamer(self.address)
            logging.info(
                f"Pulse Streamer connected at {self.address}".ljust(
                    65, ".") + "[done]"
            )
            print("Connected.\n-------------------------------------------\n")
        except AssertionError:
            logging.exception(
                f"No pulse streamer with the IP address {self.address}".ljust(
                    65, ".")
                + "[failed]"
            )

    def close(self) -> None:
        """
        There is no function for closing the connection of the device. We have
        tested that running thousands of connections does not slow down the
        execution, we assume we can call pass on the close function.
        """

    def stop(self) -> None:
        """
        Function that stofull_pulse_list the playing sequence and sets all
        the channels to a ZERO state (0V).
        """
        try:
            # define the final state of the Pulsestreamer
            _ = OutputState.ZERO()
            # force the final state.
            self.pulser.forceFinal()
            # print a text if the program has successfully ended
            if not self.pulser.isStreaming():
                print("Stop PulseStreamer: The sequence has been stoped.")
                logging.info(
                    "Pulse Streamer: stopped pulse sequence execution".ljust(
                        65, ".")
                    + "[done]"
                )
            else:
                logging.warning(
                    "Warning full_pulse_listtreamer.stop(): The sequence could\
                            not be stoped".ljust(
                        65, "."
                    )
                    + "[done]"
                )

        except AttributeError:
            logging.exception(
                "Pulse Streamer: error stopping pulse sequence".ljust(65, ".")
                + "[done]"
            )

    def writeDigSeq(self, channel_key: str) -> List[Tuple[int, int]]:
        """
        Parameters
        ----------
        channel_key : str
            channel_key of the pulse to be written (LASER, MW or READ)

        Recieves a dictionary of pulses and returns sequence for the
        PulseStreamer of the given channel: LASER, MW or READ.
        """
        self.channel_key = channel_key
        self.seq = []  # sequence of the channel
        pointer_i = 0  # pointer in time
        # Check if the asked channel_key exists in the file
        if self.channel_key not in list(self.pulse_list.keys()):
            logging.error("KeyError: No element named " +
                          str(self.channel_key) + ".")
            raise KeyError

        for i in range(len(self.pulse_list[self.channel_key])):
            # Start and length of the pulse turned into
            # float in case it has str format.
            start_pulse_i = (
                float(
                    self.pulse_list.get(self.channel_key)
                    .get("pulse" + str(i + 1))
                    .get("start")
                )
                * 1e3
            )
            len_pulse_i = (
                float(
                    self.pulse_list.get(self.channel_key)
                    .get("pulse" + str(i + 1))
                    .get("duration")
                )
                * 1e3
            )
            # Check if pulses are well defined
            if pointer_i > start_pulse_i:
                logging.error(
                    "Error: "
                    + self.channel_key
                    + " sequence definition makes no sense, pulses are overlaping!"
                )
                raise PulseSequenceError

            # Check for unsupported analog signals
            freq_pulse_i = (
                self.pulse_list.get(self.channel_key)
                .get("pulse" + str(i + 1))
                .get("frequency")
            )
            if freq_pulse_i != 0:
                logging.warning(
                    "Warning: Frequency different than 0. This programm does not support analog signals. Set frequency to 0."
                )
                raise PulseSequenceError

            ampl_pulse_i = (
                self.pulse_list.get(self.channel_key)
                .get("pulse" + str(i + 1))
                .get("amplitude")
            )
            if ampl_pulse_i != 1 or ampl_pulse_i is None:
                logging.warning(
                    "Warning: Amplitude of the pulse different than 1 (can only be 0 or 1). This programm does not support analog signals. Set amplitude to 1."
                )
                raise PulseSequenceError

            phase_pulse_i = (
                self.pulse_list.get(self.channel_key)
                .get("pulse" + str(i + 1))
                .get("phase")
            )
            if phase_pulse_i != 0:
                logging.warning(
                    "Warning: Phase of the pulse different than 0. This programm does not support analog signals. Set amplitude to 1."
                )
                raise PulseSequenceError

            # Check for non-multples of the sampling time.
            if (start_pulse_i - round(start_pulse_i) != 0) or (
                len_pulse_i - round(len_pulse_i) != 0
            ):
                logging.warning(
                    "Warning: Sampling unit is 1ns. Time values are being rounded."
                )
                # Round the values and turn into integers
                start_pulse_i = int(round(start_pulse_i))
                len_pulse_i = int(round(len_pulse_i))
                # Append a low and a high for each pulse: ___----
                self.seq.append((start_pulse_i - pointer_i, 0))
                self.seq.append((len_pulse_i, 1))
                # Update pointer
                pointer_i = start_pulse_i + len_pulse_i

            else:
                # Turn into integers
                start_pulse_i = int(start_pulse_i)
                len_pulse_i = int(len_pulse_i)
                # Append a low and a high for each pulse: ___----
                self.seq.append((start_pulse_i - pointer_i, 0))
                self.seq.append((len_pulse_i, 1))
                # Update pointer
                pointer_i = start_pulse_i + len_pulse_i

        # Check if the sequence is longer than the defined total time.
        if pointer_i > self.total_duration and self.total_duration_unparsed != "ignore":
            logging.error(
                f"Error: {self.channel_key} duration exceeds the defined total time."
            )
            raise PulseSequenceError
        # Add the final low to make the sequence last its length
        if self.total_duration_unparsed != "ignore":
            self.seq.append((self.total_duration - pointer_i, 0))
        return self.seq

    def plot_sequence(self) -> None:
        """
        From the given file plots the defined sequences
        """
        # check if the sequence has been loaded.
        if self.pulser.isStreaming() is True:
            self.sequence.plot()
        else:
            print(
                "Warning (plot_sequence()): No sequence is streaming in the PulseStreamer."
            )

    def load_sequence(self, ps_yaml_file: str = "sequence_0.yaml") -> None:
        """
        Calls the WriteDigSig() function and loads the corresponding sequences
        to the respective channels.
        """
        try:
            # Selected folder:
            self.yaml_file = set_up.get_seq_dir() / ps_yaml_file
            with open(self.yaml_file, "r", encoding="utf-8") as file:
                full_pulse_list = yaml.load(file, Loader=yaml.FullLoader)
            # PulseStreamer consumes the expanded pulse program directly; it
            # does not implement Tek AWG parent/child sequencer compression.
            _validate_synchroniser_sequence_mode(
                full_pulse_list, "PulseStreamer", ("flat",)
            )
            sequence_order = full_pulse_list["sequencing_order"]
            sequencing_repeats = full_pulse_list["sequencing_repeats"]

            total_duration_unparsed = full_pulse_list["total_duration"]
            self.total_duration_unparsed = total_duration_unparsed
            if total_duration_unparsed == "ignore":
                self.total_duration = np.inf
            if total_duration_unparsed != "ignore":
                total_duration = float(
                    total_duration_unparsed) * 1e3  # convert to ns
                if total_duration - round(total_duration) != 0:
                    logging.warning(
                        "Warning: The total duration is not multiple of the\
                                sampling time and is being rounded!".ljust(
                            65, "."
                        )
                        + "[WARNING]"
                    )
                    self.total_duration = int(round(total_duration))
                else:
                    self.total_duration = int(total_duration)

            # Generate Sequence objects for all pulseseqeunce blocks.
            # These will be sequenced together later.
            sequences_to_write = {}
            for block in set(sequence_order):
                sequences_to_write[block] = Sequence()
                self.pulse_list = full_pulse_list[block]
                self.check_types(self.pulse_list)
                for channel in self.pulse_list:
                    sequences_to_write[block].setDigital(
                        self.channel_mapping[channel], self.writeDigSeq(
                            channel)
                    )
            self.sequence = Sequence()
            for block, repetitions in zip(sequence_order, sequencing_repeats):
                self.sequence += repetitions * sequences_to_write[block]

        except AttributeError:
            logging.exception("pulseseqeunce upload failed")

    def check_types(self, pulse_list) -> None:
        for channel in pulse_list:
            for pulse, pulse_params in pulse_list[channel].items():
                for par, par_value in pulse_params.items():
                    pulse_list[channel][pulse][par] = float(par_value)

    def run(self) -> None:
        """
        Function that triggers the device:
        send trigger + play sequence one time.
        For now pass, write it later.
        """
        try:
            # never runs the seq
            n_runs = 1

            # reset the device - all outputs 0V
            self.pulser.reset()
            self.pulser.constant(OutputState.ZERO())  # all outputs 0V
            final = OutputState.ZERO()

            # Start the sequence after the upload and disable
            # the retrigger-function
            start = TriggerStart.IMMEDIATE
            rearm = TriggerRearm.MANUAL
            self.pulser.setTrigger(start=start, rearm=rearm)

            # upload the sequence and arm the device
            self.pulser.stream(self.sequence, n_runs, final)
            while self.pulser.isStreaming():
                pass
            # check if the sequence has been started correctly.
            logging.info("Pulse Strearmer: sent run signal".ljust(
                65, ".") + "[done]")

        except AttributeError:
            logging.exception(
                "Pulse Strearmer: problem setting to run".ljust(
                    65, ".") + "[done]"
            )

    def trigger(self) -> None:
        """
        Function that sets the Pulser  to do one loop of the previously-
        defined sequence. It does not ask for a Trigger. It sets the final
        state to the ZERO state. Resets the channels before re-streaming.
        """
        self.pulser.rearm()
        self.pulser.startNow()
        logging.info(
            "Pulse Strearmer: Sent signal to play sequence".ljust(
                65, ".") + "[done]"
        )


class MockGenerator(Synchroniser):
    def __init__(self, configuration: Dict[str, Any], channel_mapping: Dict[str, Any]):
        self.channel_mapping = channel_mapping
        self.device_type: str = "MockGenerator"
        self.max_sequence_steps: int = 16_384
        self.max_step_repeat: int = 1_048_576

        Synchroniser.__init__(self)
        # Retain TekAWG YAML keys so the mock can dry-run the same config.
        self.attribute_map["awg_max_sequence_steps"] = (
            self._set_max_sequence_steps
        )
        self.attribute_map["awg_max_step_repeat"] = self._set_max_step_repeat
        self.initial_configuration_dict = configuration
        if configuration is not None:
            self._update_from_configuration(configuration)
        logging.info("MockSynchroniser instance created".ljust(
            65, ".") + "[done]")

    def __repr__(self) -> str:
        return f"MockGenerator(configuration: {self.initial_configuration_dict}, channel_mapping: {self.channel_mapping})"

    def __str__(self) -> str:
        return f"Synchronizer of type MockGenerator(configuration: {self.initial_configuration_dict}, channel_mapping: {self.channel_mapping})"

    def open(self) -> None:
        logging.info("Opened MockSynchroniser".ljust(65, ".") + "[done]")

    def load_sequence(self, ps_yaml_file: str = "sequence_0.yaml") -> None:
        try:
            self.yaml_file = set_up.get_seq_dir() / ps_yaml_file
            with open(self.yaml_file, "r", encoding="utf-8") as file:
                full_pulse_list = yaml.load(file, Loader=yaml.FullLoader)
            total_duration = (
                float(full_pulse_list["total_duration"]) * 1e3
            )  # convert to ns
            sequence_order = full_pulse_list["sequencing_order"]
            sequencing_repeats = full_pulse_list["sequencing_repeats"]
            # Mock accepts repeated_child as a dry run of the Tek AWG upload
            # strategy. It validates the metadata but still has no hardware
            # sequencer to program.
            _validate_synchroniser_sequence_mode(
                full_pulse_list, "MockSynchroniser", ("flat", "repeated_child")
            )
            self._validate_awg_sequence_options(
                full_pulse_list, sequence_order, sequencing_repeats
            )
            if total_duration - round(total_duration) != 0:
                logging.warning(
                    "Warning: The total duration is not multiple of the sampling time and is being rounded!"
                )
                self.total_duration = int(round(total_duration))
            else:
                self.total_duration = int(total_duration)

            logging.info(
                "Loaded sequence for MockSynchroniser".ljust(
                    65, ".") + "[done]"
            )

        except AttributeError:
            logging.exception(
                "Caught attribute error when writing loading from yaml pulse sequence"
            )

    def _validate_awg_sequence_options(
        self,
        full_pulse_list: Dict[str, Any],
        sequence_order: List[str],
        sequencing_repeats: List[int],
    ) -> None:
        """Dry-run TekAWG sequence-mode metadata for mock measurements.

        The mock does not send SCPI commands or compress waveforms. It checks
        that the expanded logical sequence can be represented by the configured
        repeated_child parent/child layout, so mock measurements catch the same
        configuration mistakes before the YAML is sent to a real AWG.
        """

        mode = str(full_pulse_list.get("awg_sequence_mode", "flat"))
        if mode == "flat":
            logging.info("MockSynchroniser AWG sequence mode: flat")
            return
        if mode != "repeated_child":
            raise ValueError(
                f"Unsupported awg_sequence_mode for MockSynchroniser: {mode!r}. "
                "Supported values are 'flat' and 'repeated_child'."
            )

        if len(sequence_order) != len(sequencing_repeats):
            raise ValueError(
                "MockSynchroniser sequence metadata mismatch: "
                f"{len(sequence_order)} sequence entries but "
                f"{len(sequencing_repeats)} repeat counts."
            )

        previous_options = getattr(self, "sequence_options", {})
        self.sequence_options = {
            key: full_pulse_list[key]
            for key in ("awg_sequence_mode", "awg_repeated_child")
            if key in full_pulse_list
        }
        try:
            logical_steps = []
            for block, repeat in zip(sequence_order, sequencing_repeats):
                repeat = int(repeat)
                self._validate_awg_repeat_count(repeat, f"step {len(logical_steps) + 1}")
                logical_steps.append(AWGenerator.AWGSequenceStep(str(block), repeat, ()))
            prefix, child, repetitions, suffix = self._validate_repeated_child_region(
                logical_steps
            )
        finally:
            self.sequence_options = previous_options

        summary = (
            "MockSynchroniser AWG sequence mode: repeated_child\n"
            f"Expanded logical steps: {len(logical_steps)}\n"
            f"Prefix steps: {len(prefix)}\n"
            f"Child steps: {len(child)}\n"
            f"Child repetitions: {repetitions}\n"
            f"Suffix steps: {len(suffix)}"
        )
        print(summary)
        logging.info(
            "MockSynchroniser AWG sequence mode: repeated_child; "
            "expanded_logical_steps=%s; prefix_steps=%s; child_steps=%s; "
            "child_repetitions=%s; suffix_steps=%s",
            len(logical_steps),
            len(prefix),
            len(child),
            repetitions,
            len(suffix),
        )

    def _validate_awg_repeat_count(self, repeat: int, context: str) -> None:
        if repeat <= 0:
            raise ValueError(f"MockSynchroniser AWG {context} repeat count must be positive.")
        if repeat > self.max_step_repeat:
            raise ValueError(
                f"MockSynchroniser AWG {context} repeat count {repeat} exceeds "
                f"the configured AWG limit of {self.max_step_repeat}."
            )

    def _set_max_sequence_steps(self, max_sequence_steps: int) -> None:
        self.max_sequence_steps = _validate_awg_limit(
            max_sequence_steps,
            "awg_max_sequence_steps",
            "MockSynchroniser",
        )

    def _set_max_step_repeat(self, max_step_repeat: int) -> None:
        self.max_step_repeat = _validate_awg_limit(
            max_step_repeat,
            "awg_max_step_repeat",
            "MockSynchroniser",
        )

    def _validate_repeated_child_region(
        self, steps: list[AWGenerator.AWGSequenceStep]
    ) -> tuple[list[AWGenerator.AWGSequenceStep], list[AWGenerator.AWGSequenceStep], int, list[AWGenerator.AWGSequenceStep]]:
        config = self.sequence_options.get("awg_repeated_child", {})
        if not isinstance(config, dict):
            raise ValueError(
                "awg_repeated_child must be a mapping with prefix_steps, "
                "child_steps, and optionally repetitions."
            )
        try:
            prefix_steps = int(config.get("prefix_steps", 0))
            child_steps = int(config["child_steps"])
        except KeyError as exc:
            raise ValueError(
                "awg_repeated_child requires child_steps for repeated_child mode."
            ) from exc

        repetitions_config = config.get("repetitions")
        if prefix_steps < 0:
            raise ValueError(
                f"awg_repeated_child prefix_steps must be >= 0, got {prefix_steps}."
            )
        if child_steps <= 0:
            raise ValueError(
                f"awg_repeated_child child_steps must be > 0, got {child_steps}."
            )
        if child_steps > self.max_sequence_steps:
            raise ValueError(
                f"Repeated child sequence has {child_steps} steps, exceeding "
                f"the configured AWG limit of {self.max_sequence_steps}."
            )
        if prefix_steps + child_steps > len(steps):
            raise ValueError(
                "awg_repeated_child prefix_steps + child_steps exceeds the "
                f"logical sequence length: {prefix_steps} + {child_steps} > "
                f"{len(steps)}."
            )

        child = steps[prefix_steps : prefix_steps + child_steps]
        if repetitions_config is None:
            repetitions = self._infer_child_repetitions(steps, prefix_steps, child)
        else:
            repetitions = int(repetitions_config)
            if repetitions <= 0:
                raise ValueError(
                    "awg_repeated_child repetitions must be > 0, got "
                    f"{repetitions}."
                )
            expected_end = prefix_steps + repetitions * child_steps
            if expected_end > len(steps):
                available_steps = len(steps) - prefix_steps
                max_complete_repetitions = available_steps // child_steps
                raise ValueError(
                    "awg_repeated_child does not match the expanded logical "
                    "sequence. The configured repeated region would end after "
                    f"{prefix_steps} + {repetitions} * {child_steps} = "
                    f"{expected_end} steps, but the generated sequence has only "
                    f"{len(steps)} steps. After the {prefix_steps} prefix steps, "
                    f"only {available_steps} steps remain, which can contain at "
                    f"most {max_complete_repetitions} complete child repetitions "
                    f"of {child_steps} steps. Check that n_meas/repetitions and "
                    "len(cycle_order)/child_steps are calculated from the same "
                    "sequence that is written to sequencing_order."
                )
            for repetition_index in range(repetitions):
                start = prefix_steps + repetition_index * child_steps
                current_child = steps[start : start + child_steps]
                if current_child != child:
                    raise ValueError(
                        "Repeated child block mismatch at repetition "
                        f"{repetition_index + 1}. Sequence names and repeat "
                        "counts must match exactly for repeated_child mode."
                    )

        self._validate_awg_repeat_count(repetitions, "child-sequence parent")
        suffix_start = prefix_steps + repetitions * child_steps
        suffix = steps[suffix_start:]
        compact_body_steps = prefix_steps + 1 + len(suffix)
        if compact_body_steps > self.max_sequence_steps:
            raise ValueError(
                f"Compact AWG parent/body sequence has {compact_body_steps} steps, "
                f"exceeding the configured AWG limit of {self.max_sequence_steps}."
            )
        return steps[:prefix_steps], child, repetitions, suffix

    def _infer_child_repetitions(
        self, steps: list[AWGenerator.AWGSequenceStep], prefix_steps: int, child: list[AWGenerator.AWGSequenceStep]
    ) -> int:
        child_steps = len(child)
        repetitions = 0
        start = prefix_steps
        while steps[start : start + child_steps] == child:
            repetitions += 1
            start += child_steps
        if repetitions < 2:
            raise ValueError(
                "Could not infer awg_repeated_child repetitions: at least two "
                "identical child occurrences are required."
            )
        return repetitions

    def run(self) -> None:
        logging.info("Sent run to MockSynchroniser".ljust(65, ".") + "[done]")

    def trigger(self) -> None:
        logging.info("Sent trigger from MockSynchroniser".ljust(
            65, ".") + "[done]")

    def stop(self) -> None:
        logging.info("Stopped MockSynchroniser".ljust(65, ".") + "[done]")

    def close(self) -> None:
        logging.info("Closed MockSynchroniser".ljust(65, ".") + "[done]")


class PulseBlaster(Synchroniser):
    """
    Synchroniser implementation for SpinCore PulseBlasterESR-PRO boards
    (e.g., PBESR-PRO-500-PCI, Firmware ID 17-16).

    Handles instruction quantization, Short-Pulse control bits (bits 21-23),
    and sequence programming via SpinAPI.
    """

    # Mapping from clock-cycle count (1..5) to SpinCore Short-Pulse flag bits (bits 23-21).
    # For standard instructions (>= 6 clock cycles), bits 23-21 must be set to spapi.ON (0xE00000).
    SHORT_PULSE_FLAGS: Dict[int, int] = {
        1: spapi.ONE_PERIOD,    # 0x200000 -> 1 clock period  (2 ns @ 500 MHz)
        2: spapi.TWO_PERIOD,    # 0x400000 -> 2 clock periods (4 ns @ 500 MHz)
        3: spapi.THREE_PERIOD,  # 0x600000 -> 3 clock periods (6 ns @ 500 MHz)
        4: spapi.FOUR_PERIOD,   # 0x800000 -> 4 clock periods (8 ns @ 500 MHz)
        5: spapi.FIVE_PERIOD,   # 0xA00000 -> 5 clock periods (10 ns @ 500 MHz)
    }

    def __init__(
        self, configuration: Dict[str, Any], channel_mapping: Dict[str, Any]
    ) -> None:
        """
        Configure the PB board core clock frequency, minimum instruction
        clock cycles, and PB channel connections.
        """
        if spapi is None:
            raise RuntimeError(
                "This class requires 'spinapi' by SpinCore to be installed and functional"
            )
        self.device_type: str = "PulseBlaster"
        self.samprate: float = 500.0  # Core clock in MHz (1 cycle = 2 ns)
        # PBESR-PRO-500 requires 6 clock cycles (12 ns) for standard instructions;
        # 1 to 5 cycles (2-10 ns) are handled via the Short-Pulse feature.
        self.pb_min_instr_clk_cycles: int = 6
        self.channel_mapping = channel_mapping

        Synchroniser.__init__(self)
        self.attribute_map["sampling_rate"] = self._set_sampling_rate_attribute
        self.attribute_map["min_instr_clk_cycles"] = self._set_min_instr_clk_cycles
        self.initial_configuration_dict = configuration
        if configuration is not None:
            self._update_from_configuration(configuration)

    def __repr__(self) -> str:
        return (
            f"PulseBlaster(configuration: {self.initial_configuration_dict}, "
            f"channel_mapping: {self.channel_mapping})"
        )

    def __str__(self) -> str:
        return (
            f"Synchronizer of type PulseBlaster(configuration: {self.initial_configuration_dict}, "
            f"channel_mapping: {self.channel_mapping})"
        )

    def open(self) -> None:
        """Initialize the PulseBlaster hardware and set its core clock."""
        self.configure_pb()

    def load_sequence(self) -> None:
        """Compile the YAML sequence into bitmasks/durations and upload to the board."""
        yaml_sequence_transpiler = PulseBlasterSequence(self.channel_mapping)
        yaml_sequence_transpiler.parse_pulse_sequence_file()
        channel_bit_mask, pulse_duration_list = yaml_sequence_transpiler.compile()
        self.program_pb(channel_bit_mask, pulse_duration_list)

    def close(self) -> None:
        """Release communication with the PulseBlaster board."""
        status = spapi.pb_close()
        self.error_catcher(status)

    def run(self) -> None:
        """Start execution of the programmed pulse sequence."""
        status = spapi.pb_start()
        self.error_catcher(status)
        print(colored("Started execution of Pulseblaster card pulse program!", "green"))

    def trigger(self) -> None:
        """Trigger execution of the programmed pulse sequence."""
        status = spapi.pb_start()
        self.error_catcher(status)
        print(colored("Started execution of Pulseblaster card pulse program!", "green"))

    def stop(self) -> None:
        """Stop execution of the pulse sequence and reset TTL outputs to LOW."""
        status = spapi.pb_stop()
        self.error_catcher(status)
        print(colored("Stopped execution of Pulseblaster card pulse program!", "green"))

    def error_catcher(self, status: int) -> None:
        """Check SpinAPI return codes (< 0 indicates an error) and exit on failure."""
        if status < 0:
            print("Error: ", spapi.pb_get_error())
            sys.exit()

    def configure_pb(self) -> None:
        """Initialize the PulseBlaster board and configure the core clock frequency."""
        spapi.pb_set_debug(0)
        status = spapi.pb_init()
        self.error_catcher(status)
        spapi.pb_core_clock(self.samprate)

    def _quantize_duration_and_flags(
        self, raw_bitmask: int, pulse_duration_us: float
    ) -> Tuple[int, float]:
        """
        Convert a requested pulse duration (in microseconds) to the nearest
        integer number of clock cycles (using round-to-even) and attach the
        required PulseBlaster control bits (bits 21-23).

        Parameters
        ----------
        raw_bitmask : int
            Output TTL channel bitmask (bits 0-20).
        pulse_duration_us : float
            Requested instruction duration in microseconds.

        Returns
        -------
        Tuple[int, float]
            (full_flag_word, hardware_duration_us) to pass to pb_inst_pbonly.
        """
        # Clock period in microseconds (e.g., 1 / 500 MHz = 0.002 us = 2 ns)
        clk_period_us = 1.0 / self.samprate
        min_instr_us = self.pb_min_instr_clk_cycles * clk_period_us

        # Quantize duration to nearest integer clock cycle (round-half-to-even)
        clk_cycles = max(1, round(pulse_duration_us * self.samprate))
        snapped_duration_us = clk_cycles * clk_period_us

        if not np.isclose(pulse_duration_us, snapped_duration_us, rtol=0, atol=1e-9):
            logging.warning(
                f"Pulse duration {pulse_duration_us} us is not an integer multiple of "
                f"{clk_period_us * 1e3:.1f} ns ({clk_cycles} cycles). "
                f"Rounded to {snapped_duration_us} us."
            )

        if clk_cycles < self.pb_min_instr_clk_cycles:
            # Short-Pulse mode (1..5 clock cycles):
            # Bits 23-21 encode the active pulse width in clock periods, while the
            # hardware instruction length is held at the minimum instruction duration.
            short_pulse_bits = self.SHORT_PULSE_FLAGS[clk_cycles]
            full_flags = raw_bitmask | short_pulse_bits
            hw_duration_us = min_instr_us
        else:
            # Normal mode (>= 6 clock cycles):
            # Bits 23-21 must be 111 (spapi.ON = 0xE00000) so outputs stay enabled
            # for the entire instruction duration.
            full_flags = raw_bitmask | spapi.ON
            hw_duration_us = snapped_duration_us

        return full_flags, hw_duration_us

    def program_pb(
        self, channel_bit_masks: List[int], pulse_duration_list: List[float]
    ) -> None:
        """
        Program the PulseBlaster instruction memory from compiled channel
        bitmasks and durations (in microseconds).
        """
        self.start_programming()

        min_instr_us = self.pb_min_instr_clk_cycles / self.samprate
        num_instructions = len(channel_bit_masks)
        start_instr_num = 0

        for i, (raw_bitmask, pulse_duration_us) in enumerate(
            zip(channel_bit_masks, pulse_duration_list)
        ):
            full_flags, hw_duration_us = self._quantize_duration_and_flags(
                raw_bitmask, pulse_duration_us
            )

            # Determine instruction opcode:
            # First and intermediate steps CONTINUE; final step BRANCHes back to start.
            if i == num_instructions - 1:
                opcode = spapi.Inst.BRANCH
                inst_data = start_instr_num
            else:
                opcode = spapi.Inst.CONTINUE
                inst_data = 0

            # SpinAPI expects duration in nanoseconds (hw_duration_us * spapi.us)
            status = spapi.pb_inst_pbonly(
                full_flags,
                opcode,
                inst_data,
                hw_duration_us * spapi.us,
            )
            self.error_catcher(status)

            if i == 0:
                start_instr_num = status

        # Append final STOP instruction (12 ns at 500 MHz)
        status = spapi.pb_inst_pbonly(
            0, spapi.Inst.STOP, 0, min_instr_us * spapi.us
        )
        self.error_catcher(status)

        self.stop_programming()
        print(colored("Pulse sequence is loaded to Pulseblaster card!", "green"))

    def start_programming(self) -> None:
        """Begin writing instructions to PulseBlaster pulse program memory."""
        status = spapi.pb_start_programming(spapi.PULSE_PROGRAM)
        self.error_catcher(status)

    def stop_programming(self) -> None:
        """Finish writing instructions to PulseBlaster pulse program memory."""
        status = spapi.pb_stop_programming()
        self.error_catcher(status)

    def _set_sampling_rate_attribute(self, samprate: float) -> None:
        self.samprate = float(samprate)

    def _set_min_instr_clk_cycles(self, clk_cycles: int) -> None:
        self.pb_min_instr_clk_cycles = int(clk_cycles)
