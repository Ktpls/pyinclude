from __future__ import annotations

import asyncio
import collections
import concurrent.futures
import copy
import dataclasses
import datetime
import enum
import functools
import inspect
import io
import itertools
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import types
import typing
import contextvars
from .io import EnsureDirectoryExists
from .time import SingleSectionedTimer

EPS = 1e-10


class ParamValueUnset:
    # placeholder for param unset, use when None is a meaningful param
    def __bool__(self):
        return False


class UnionableClass:
    """
    usage like
        setting1 | setting2 | ...
    meant to act like
        def f(switch:bool = None):
            switch = switch or value_from_some_config or value_from_another_config or ...
    but in member meaning
    alike dict's "|" operator but in reversed priority
    also supports update() method, which is in same behavior as dict's update() method
    """

    def __all_field_names__(self) -> list[str]: ...

    def _all_field_names_of_dataclass(self):
        return [k.name for k in dataclasses.fields(self)]

    def __or__(self, another: typing.Self) -> typing.Self:
        assert type(self) == type(another)
        resp = copy.copy(self)
        for k in another.__all_field_names__():
            value_in_myself = getattr(resp, k)
            if value_in_myself is None or value_in_myself is ParamValueUnset:
                setattr(resp, k, getattr(another, k))
        return resp

    def update(self, another: typing.Self) -> typing.Self:
        return another | self


def DictEq(a: typing.Dict, b: typing.Dict):
    if len(a) != len(b):
        return False
    for k in a.keys():
        if k not in b.keys():
            return False
        if a[k] != b[k]:
            return False
    return True


def ListEq(a: list, b: list):
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def FloatEq(a, b, eps=1e-6):
    return abs(a - b) < eps


def IdentityMapping[T](x: T) -> T:
    return x


def ArrayFlatten(iterable, iterableType: tuple[type, ...] = (list, tuple)):
    result = list()
    for item in iterable:
        if isinstance(item, iterableType):
            result.extend(ArrayFlatten(item))
        else:
            result.append(item)
    return result


def FunctionalWrapper(f: typing.Callable) -> typing.Callable:
    @functools.wraps(f)
    def f2(self, *args, **kwargs):
        f(self, *args, **kwargs)
        return self

    return f2


def EasyWrapper(wrapperLogic=None):
    """
    use like this
        @EasyWrapper()
        def yourWrapper(f, some_arg_your_wrapper_needs):
            ...
        @yourWrapper(some_arg_your_wrapper_needs)
        def foo(func_arg):
            ...
    or
        @yourWrapper # if no arg for yourWrapper
        def foo(func_arg):
            ...
    case doesnt work:
        decorator defined as class member and called without parenthesis
            @someClassInstance.methodDecorator
            def foo(...): ...
            cuz wrapper will recieve the instance as the first arg, and the foo as the second
            making easywrapper confused with wrapping a class with a method as arg
            use this instead
                @someClassInstance.methodDecorator()
                def foo(func_arg): .
    somehow buggy but works almost fine
    ###############
    note that python design is piece of shit
    ###############

    known issue:

    """

    def toGetWrapperLogic(wrapperLogic):
        def newWrapper(*arg, **kw):
            def toGetFuncLogic(funcLogic):
                return wrapperLogic(funcLogic, *arg, **kw)

            if (
                len(arg) == 1
                and len(kw) == 0
                and (inspect.isfunction(arg[0]) or inspect.isclass(arg[0]))
                and [
                    1
                    for k, v in inspect.signature(wrapperLogic).parameters.items()
                    if (
                        v.default == inspect.Parameter.empty
                        and v.kind
                        not in (
                            inspect.Parameter.VAR_POSITIONAL,  # *a
                            inspect.Parameter.VAR_KEYWORD,  # **kw
                        )
                    )
                ].__len__()
                == 1
            ):
                # to find if its possible to call without parens
                return wrapperLogic(arg[0])
            else:
                # calling without parens
                return toGetFuncLogic

        return newWrapper

    if wrapperLogic is not None:
        return toGetWrapperLogic(wrapperLogic)
    else:
        # calling without parens
        return toGetWrapperLogic


class BeanUtil:
    @dataclasses.dataclass
    class CopyOption:
        ignoreNoneInSrc: bool = True
        recursive: bool = True

    """
    have to deal with dict, object, and class(only on dest)
    """

    @staticmethod
    def _GetClassDeclFields(clz):
        parents = NormalizeIterableOrSingleArgToIterable(clz.__base__)
        result = dict()
        for p in parents:
            if p == object:
                continue
            result.update(BeanUtil._GetClassDeclFields(p))
        if hasattr(clz, "__annotations__"):
            # override
            result.update(clz.__annotations__)
        return result

    @staticmethod
    def _GetClassInstanceFields(inst):
        staticFields = BeanUtil._GetClassDeclFields(type(inst))
        dynamicFields = {k: type(v) for k, v in inst.__dict__.items()}
        return {**dynamicFields, **staticFields}

    @staticmethod
    def _GetEmptyInstanceOfClass(cls):
        if cls == int:
            return 0
        if cls == str:
            return ""
        if cls == bool:
            return False
        if cls == float:
            return 0.0
        if cls in (dict, list, tuple, set):
            return cls()
        if hasattr(cls, "__init__") and hasattr(cls.__init__, "__code__"):
            args = inspect.getargs(cls.__init__.__code__)
            if len(args) > 1:
                # found init with arg more than self
                inst = object.__new__(cls)
                fields = BeanUtil._GetClassDeclFields(cls)
                for name, taipe in fields.items():
                    """
                    for taipe as class, its possible to recursively call GetEmptyInstance
                    but taipe could be str, or typing.GenericAlias
                    """
                    setattr(inst, name, None)
                return inst
        return cls()

    class _TypeResolution:
        def __init__(self, taipe):
            self.taipe = taipe

        def getPlainType(self):
            # ensure not GenericAlias
            if isinstance(self.taipe, types.GenericAlias):
                return self.taipe.__origin__
            else:
                return self.taipe

        def getChild(self, key) -> "BeanUtil._TypeResolution":
            taipe = None
            if isinstance(self.taipe, dict):
                taipe = None
            elif self.taipe is None or isinstance(self.taipe, str):
                # not type annotated, or annotated like field:"some class" so i cant process
                taipe = None
            elif hasattr(self.taipe, "__annotations__"):
                taipe = self.taipe.__annotations__.get(key, None)
            elif isinstance(self.taipe, types.GenericAlias):
                # typing.GenericAlias, or <container>[<element>] like
                if BeanUtil._isFlatCollection(self.taipe.__origin__) and isinstance(
                    key, int
                ):
                    if hasattr(self.taipe, "__args__"):
                        taipe = self.taipe.__args__[0]
                elif self.taipe.__origin__ in (dict):
                    taipe = self.taipe.__args__[1]

            return BeanUtil._TypeResolution(taipe)

        def getType(self):
            return self.taipe

    @staticmethod
    def _PrimaryTypeConversionFunc(taipe, obj):
        if taipe is None:
            return obj
        try:
            return taipe(obj)
        except:
            return obj

    @staticmethod
    def ObjectSerializer(o):
        # difference between this and toMap() is
        # this should always return a serializable,
        # while toMap() may give up further conversion

        # try parse with dict
        if hasattr(o, "__dict__"):
            member = {k: v for k, v in o.__dict__.items() if not str.startswith(k, "_")}
            if len(member) != 0:
                return member
        # try repr
        if hasattr(o, "__repr__"):
            try:
                return o.__repr__()
            except:
                pass
        return str(o)

    @staticmethod
    def ReprObject(o):

        return json.dumps(
            o,
            indent=4,
            ensure_ascii=False,
            default=BeanUtil.ObjectSerializer,
            sort_keys=True,
        )

    @staticmethod
    def _isPrimaryType(t: type):
        return t in (int, float, str, bool, type, type(None)) or BeanUtil.isEnum(t)

    @staticmethod
    def isEnum(t):
        return issubclass(t, enum.Enum)

    @staticmethod
    def _isFlatCollection(t: type):
        return t in (list, tuple)

    @staticmethod
    def _isCustomStructure(t: type):
        return not BeanUtil._isPrimaryType(t) and not BeanUtil._isFlatCollection(t)

    @dataclasses.dataclass
    class CompatibleStructureOperator:
        obj: typing.Any
        objtype: type = None
        objtypeRes: "BeanUtil._TypeResolution" = None
        fieldType: dict[str, type] | type = None

        def __post_init__(self):
            self.objtype = self.objtype or type(self.obj)
            self.objtypeRes = BeanUtil._TypeResolution(self.objtype)

        def _init_type_info(self):
            if self.fieldType is None:
                instFields = dict()
                if self.objtypeRes.getPlainType() in (list, tuple):
                    instFields = (
                        BeanUtil._TypeResolution(self.objtype)
                        .getChild(0)
                        .getPlainType()
                    )
                elif self.objtypeRes.getPlainType() == dict:
                    instFields = (
                        BeanUtil._TypeResolution(self.objtype)
                        .getChild(None)
                        .getPlainType()
                    )
                else:
                    instFields = BeanUtil._GetClassInstanceFields(self.obj)
                self.fieldType = instFields

        def typeInfo(self, key):
            self._init_type_info()
            if isinstance(self.fieldType, dict):
                return self.fieldType.get(key, None)
            else:
                return self.fieldType

        def getter(self):
            src = self.obj
            if BeanUtil._isFlatCollection(self.objtypeRes.getPlainType()):
                ret = enumerate(src)
            elif self.objtypeRes.getPlainType() == dict:
                ret = src.items()
            else:
                ret = src.__dict__.items()
            return ret

        def isSettable(self, key):
            if self.objtypeRes.getPlainType() == list:
                return True
            elif self.objtypeRes.getPlainType() == dict:
                return True
            elif self.objtypeRes.getPlainType() == tuple:
                return False
            else:
                self._init_type_info()
                return key in self.fieldType

        def set(self, key, value):
            if self.objtypeRes.getPlainType() == list:

                def ListSetter(obj: list, k, v):
                    if k >= len(obj):
                        obj.extend([None] * (k - len(obj) + 1))
                    obj[k] = v

                ListSetter(self.obj, key, value)
            elif self.objtypeRes.getPlainType() == dict:

                def DictSetter(obj, k, v):
                    obj[k] = v

                DictSetter(self.obj, key, value)
            elif self.objtypeRes.getPlainType() == tuple:
                raise ValueError("can not copy to tuple")
            else:
                self._init_type_info()

                def ObjSetter(obj, k, v):
                    if k in self.fieldType:
                        # try convert it to proper type
                        v = BeanUtil._PrimaryTypeConversionFunc(self.typeInfo(k), v)
                        obj.__setattr__(k, v)

                ObjSetter(self.obj, key, value)

    @staticmethod
    def copyProperties(
        src,
        dst: object,
        option: "BeanUtil.CopyOption" = CopyOption(),
    ):
        srcType = BeanUtil._TypeResolution(type(src))
        if isinstance(dst, types.GenericAlias):
            dstType = BeanUtil._TypeResolution(dst)
            dst = BeanUtil._GetEmptyInstanceOfClass(dst.__origin__)
        elif inspect.isclass(dst):
            dstType = BeanUtil._TypeResolution(dst)
            dst = BeanUtil._GetEmptyInstanceOfClass(dst)
        else:
            dstType = BeanUtil._TypeResolution(type(dst))

        srcOp = BeanUtil.CompatibleStructureOperator(src, srcType.getType())
        dstOp = BeanUtil.CompatibleStructureOperator(dst, dstType.getType())
        if BeanUtil._isPrimaryType(srcType.getPlainType()) or BeanUtil._isPrimaryType(
            dstType.getPlainType()
        ):
            return BeanUtil._PrimaryTypeConversionFunc(dstType.getPlainType(), src)
        if (
            srcType.getPlainType() is not None
            and dstType.getPlainType() is not None
            and BeanUtil._isFlatCollection(srcType.getPlainType())
            != BeanUtil._isFlatCollection(dstType.getPlainType())
        ):
            raise ValueError("src and dst must be or not be array the same time")
        for k, v in srcOp.getter():
            if option.ignoreNoneInSrc and v is None:
                continue
            if not dstOp.isSettable(k):
                continue
            if option.recursive:
                # deep copy
                desiredType = dstOp.typeInfo(k) or type(v)
                v = BeanUtil.copyProperties(v, desiredType, option)
            dstOp.set(k, v)
        return dst

    @staticmethod
    def toJsonCompatible(src, option: "BeanUtil.CopyOption" = CopyOption()):
        if BeanUtil._isPrimaryType(type(src)):
            if BeanUtil.isEnum(type(src)):
                return src.value
            else:
                return src
        elif BeanUtil._isFlatCollection(type(src)):
            return [
                BeanUtil.toJsonCompatible(v, option)
                for v in src
                if option.ignoreNoneInSrc and v is not None
            ]
        else:
            src = BeanUtil.copyProperties(src, dict)
            return {
                k: BeanUtil.toJsonCompatible(v, option)
                for k, v in src.items()
                if option.ignoreNoneInSrc and v is not None
            }


def ComputeIfAbsent(
    dict: typing.MutableMapping, key, func: typing.Callable[[], typing.Any]
):
    if key not in dict:
        instance = dict[key] = func()
    else:
        instance = dict[key]
    return instance


class Box[T]:
    _v: typing.Optional[T]

    class EmptyBoxException(Exception): ...

    def __init__(self, initial: typing.Optional[T] = None):
        self.set(initial)

    def _raiseIfEmpty(self):
        if self.isEmpty():
            raise Box.EmptyBoxException(f"box is empty")

    def __getattr__(self, name):
        self._raiseIfEmpty()
        return getattr(self._v, name)

    def __setattr__(self, name, value):
        self._raiseIfEmpty()
        setattr(self._v, name, value)

    def get(self):
        return self._v

    def set(self, newContent):
        object.__setattr__(self, "_v", newContent)

    def clear(self):
        self.set(None)

    def isEmpty(self):
        return self._v is None


@dataclasses.dataclass
class Switch:

    onSetOn: typing.Optional[typing.Callable[[], None]] = None
    onSetOff: typing.Optional[typing.Callable[[], None]] = None
    value: bool = False
    skipRespondingOnStateUnchanged: bool = True
    """
    skipRespondingOnStateUnchanged
        if true, onSetOn/onSetOff wont be called on calling on/off if its already in that on/off state
    """

    def on(self):
        if self.onSetOn is not None:
            if self.value == True and self.skipRespondingOnStateUnchanged:
                pass
            else:
                self.onSetOn()
        self.value = True

    def off(self):
        if self.onSetOff is not None:
            if self.value == False and self.skipRespondingOnStateUnchanged:
                pass
            else:
                self.onSetOff()
        self.value = False

    def setTo(self, val: bool):
        if val:
            self.on()
        else:
            self.off()

    def switch(self):
        if self():
            self.off()
        else:
            self.on()

    def __call__(self) -> bool:
        return self.value


# @EasyWrapper
def Singleton(cls):
    """
    known issue
        say if u have two classes with inheritance:
            @Singleton
            class Parent:
                def __init__(self):
                    print("Parent init")

            @Singleton
            class Child(Parent):
                def __init__(self):
                    super(Parent, self).__init__()
                    print("Child init")
            the __new__ of Parent wont be working as what object.__new__ does
    """
    cls.__singleton_instance__ = None
    cls.__oldNew__ = cls.__new__
    cls.__oldInit__ = cls.__init__

    def newNew(the_calling_cls_i_dont_care, *args, **kwargs):
        if cls.__singleton_instance__ is None:
            instance = cls.__oldNew__(cls)
            cls.__oldInit__(instance, *args, **kwargs)
            cls.__singleton_instance__ = instance
        return cls.__singleton_instance__

    def newInit(self, *args, **kwargs): ...

    cls.__new__ = newNew
    cls.__init__ = newInit
    return cls


def NormalizeIterableOrSingleArgToIterable(arg) -> list | tuple:
    if not isinstance(arg, (list, tuple)):
        return [arg]
    return arg


T = typing.TypeVar("T")


class IterableOrSingle(list):
    Annotation = typing.Iterable[T] | T

    @staticmethod
    def adapt(data: "IterableOrSingle.Annotation"):
        return NormalizeIterableOrSingleArgToIterable(data)


class DictAsAnObject:
    def __init__(self, data):
        self.__dict__ = data

    def __getattr__(self, attr):
        return self.__dict__.get(attr)


class AnnotationUtil:
    @staticmethod
    def _checkAnnoNonexisted(obj):
        return not hasattr(obj, "__ExtraAnnotations__")

    @staticmethod
    @EasyWrapper
    def Annotation(obj, **kwargs):
        return AnnotationUtil.AnnotationWithAnyKeyType(kwargs)(obj)

    @staticmethod
    @EasyWrapper
    def AnnotationWithAnyKeyType(obj, annoDict: dict):
        if AnnotationUtil._checkAnnoNonexisted(obj):
            obj.__ExtraAnnotations__ = dict()
        obj.__ExtraAnnotations__.update(annoDict)
        return obj

    @staticmethod
    def getAnnotationDict(obj):
        if AnnotationUtil._checkAnnoNonexisted(obj):
            return dict()
        return obj.__ExtraAnnotations__

    @staticmethod
    def getAnnotation(obj, key):
        return AnnotationUtil.getAnnotationDict(obj).get(key, None)

    @staticmethod
    def isAnnotationPresentd(obj, key):
        return key in AnnotationUtil.getAnnotationDict(obj)

    @staticmethod
    @EasyWrapper
    def AnnotationClass(cls):
        def newCall(self, foo):
            AnnotationUtil.AnnotationWithAnyKeyType({cls: self})(foo)
            return foo

        cls.__call__ = newCall
        return cls


class Cache:
    class UpdateStrategy:
        class UpdateStrategyBase:
            def test(self, cache: "Cache") -> bool: ...
            def onUpdated(self, cache: "Cache") -> None: ...

        @dataclasses.dataclass
        class Outdated(UpdateStrategyBase):
            outdatedTime: float
            _lastUpdateTime: typing.Optional[float] = dataclasses.field(
                init=False, default=None
            )

            def test(self, cache: "Cache"):
                if self._lastUpdateTime is None:
                    return True
                return time.perf_counter() - self._lastUpdateTime > self.outdatedTime

            def onUpdated(self, cache: "Cache"):
                self._lastUpdateTime = time.perf_counter()

        @dataclasses.dataclass
        class Invalid(UpdateStrategyBase):
            isValid: typing.Callable[[typing.Any], bool]

            def test(self, cache: "Cache"):
                return self.isValid(cache._val)

    def __init__(
        self,
        toFetch,
        updateStrategy: "Cache.UpdateStrategy.UpdateStrategyBase | list[Cache.UpdateStrategy.UpdateStrategyBase]",
    ):
        self._toFetch = toFetch
        self.updateStrategy = NormalizeIterableOrSingleArgToIterable(updateStrategy)
        self._val = None

    def update(self):
        self._val = self._toFetch()
        for u in self.updateStrategy:
            u.onUpdated(self)

    def get(self, newest=None):
        if newest is None:
            newest = False
        if newest or any([u.test(self) for u in self.updateStrategy]):
            self.update()
        return self._val


@EasyWrapper
def RunThis[*T, R](f: typing.Callable[[*T], R], *a, **kw):
    f(*a, **kw)
    return f


def Decode(*args):
    assert len(args) % 2 == 1
    i = 0
    while True:
        if i + 1 >= len(args):
            # the default
            return args[i]
        cond, val = args[i], args[i + 1]
        if isinstance(cond, bool):
            if cond:
                return val
        elif isinstance(cond, typing.Callable):
            if len(inspect.signature(cond).parameters) == 0:
                if cond():
                    return val
            else:
                if cond(val):
                    return val
        i += 2


class MaxRetry:
    class RetryExceededException(Exception): ...

    def __init__(
        self,
        maxRetry: int = 3,
        succCond: typing.Optional[typing.Callable[[], bool]] = None,
        errOnMaxRetry=True,
    ):
        self.succCond = succCond
        self.maxRetry = maxRetry
        self.i = 0
        self.isSuccessed = False
        self.errOnMaxRetry = errOnMaxRetry

    def __iter__(self):
        return self

    def __next__(self):
        if self.i >= self.maxRetry:
            if self.errOnMaxRetry:
                raise MaxRetry.RetryExceededException("Max retry reached")
            else:
                raise StopIteration
        if self.succCond and self.succCond():
            self.isSuccessed = True
            raise StopIteration
        self.i += 1
        return self.i


@EasyWrapper
def StaticCall(cls):
    cls.__new__ = lambda cls, *a, **kw: getattr(cls, "__call__")(*a, **kw)
    return cls


@EasyWrapper
def ComparatorOverloadedByPred(cls, Pred):
    cls.__lt__ = lambda a, b: Pred(a) < Pred(b)
    cls.__le__ = lambda a, b: Pred(a) <= Pred(b)
    cls.__gt__ = lambda a, b: Pred(a) > Pred(b)
    cls.__ge__ = lambda a, b: Pred(a) >= Pred(b)
    cls.__eq__ = lambda a, b: Pred(a) == Pred(b)
    cls.__ne__ = lambda a, b: Pred(a) != Pred(b)
    return cls


@dataclasses.dataclass
class Section:
    start: typing.Optional[int] = None
    end: typing.Optional[int] = None

    def __len__(self):
        assert self.start is not None and self.end is not None
        return self.end - self.start

    def cut(self, container):
        return container[self.start : self.end]


def AutoFunctional(clz):
    for name, func in clz.__dict__.items():
        if not callable(func):
            continue
        if inspect.isclass(func):
            continue
        # only specified to be Self
        retanno = inspect.signature(func).return_annotation
        if retanno is None or (
            retanno is not typing.Self
            and retanno != "typing.Self"
            and retanno != "Self"
        ):
            continue
        if isinstance(func, staticmethod):
            continue
        if name == "__init__":
            continue

        def funcToFunctional(func):
            def functionalWrapped(self, *args, **kw):
                func(self, *args, **kw)
                return self

            return functionalWrapped

        setattr(clz, name, funcToFunctional(func))
    return clz


def NormalizeCrlf(s: str):
    return s.replace("\r\n", "\n").replace("\r", "\n")


class LazyLoading:
    """
    usage:
        class Clz(LazyLoading):
            a: int = LazyLoading.LazyField(lambda self: 1)
            b: int = LazyLoading.LazyField(lambda self: self.a + 1)
            c: int = LazyLoading.LazyField(lambda self: self.b + 1)
        clz = Clz()
    known issue:
        when using dataclass to initialize, all lazy fields will be initialized on creating
    """

    @dataclasses.dataclass
    class LazyField:
        fetcher: typing.Callable

    def _raw_get(self, name):
        return super().__getattribute__(name)

    def _raw_set(self, name, value):
        setattr(self, name, value)

    def _is_uninitialized(self, name):
        return isinstance(self._raw_get(name), LazyLoading.LazyField)

    def __getattribute__(self, name):
        value = super().__getattribute__(name)
        if isinstance(value, LazyLoading.LazyField):
            value = value.fetcher(self)
            self._raw_set(name, value)
        return value


class PositionalArgsResolvedAsNamedKwargs:
    def __init__(
        self,
        func: typing.Callable,
    ):
        self.func = func
        self.parameters_of_signature = list(inspect.signature(func).parameters.items())

    def apply(
        self,
        modifier: typing.Callable[[str, typing.Any], typing.Any],
        args: list[typing.Any],
        kwargs: dict[str, typing.Any],
    ):
        """
        modifier:
            param:
                name of param
                value of param
            return:
                value result of modified param
        """
        args = [
            modifier(name, val_arg)
            for val_arg, (name, param) in zip(args, self.parameters_of_signature)
        ]
        kwargs = {k: modifier(k, v) for k, v in kwargs.items()}
        return args, kwargs


class BashProcess:
    # interactive!
    proc: typing.Optional[subprocess.Popen] = None
    END_OF_COMMAND = "@@@@END_OF_BASH_PROCESS_COMMAND_ROUND@@@@"

    def __init__(self): ...

    def enter(self):
        if sys.platform == "win32":
            shell = "cmd"
        else:
            shell = "bash"
        self.proc = subprocess.Popen(
            shell,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        os.set_blocking(self.proc.stdout.fileno(), False)

    def exit(self):
        self.proc.stdin.close()
        self.proc.terminate()
        self.proc.wait()

    def __enter__(self):
        self.enter()
        return self

    def __exit__(self, *a, **kw):
        self.exit()
        return False

    def send_command(self, command):
        """
        returns until process finished!
        """
        command = f"{command}\necho '{self.END_OF_COMMAND}'\n"
        self.proc.stdin.write(command)
        self.proc.stdin.flush()

        output = []
        while True:
            line = self.proc.stdout.readline()
            if self.END_OF_COMMAND + "\n" == line:
                break
            if not line:
                break
            output.append(line.strip())
        return output


async def GatherAsyncFutureGenerator[T](
    gen: typing.AsyncGenerator[typing.Coroutine[typing.Any, typing.Any, T], typing.Any],
    concurrency=None,
) -> typing.AsyncGenerator[T, typing.Any]:
    """逐个处理完成的任务，内存占用恒定"""
    lfuture: collections.deque[asyncio.Task] = collections.deque()
    lrunning_future: set[asyncio.Task] = set()

    async for coro in gen:
        task = asyncio.create_task(coro)
        lfuture.append(task)
        lrunning_future.add(task)
        # 当任务数达到阈值时，等待最早完成的，释放内存
        if concurrency and len(lrunning_future) >= concurrency:
            done, pending = await asyncio.wait(
                lrunning_future, return_when=asyncio.FIRST_COMPLETED
            )
            lrunning_future = pending
            while True:
                if not lfuture:
                    break
                fut = lfuture[0]
                if not fut.done():
                    break
                yield fut.result()
                lfuture.popleft()

    # 处理剩余任务
    if lrunning_future:
        done, pending = await asyncio.wait(
            lrunning_future, return_when=asyncio.ALL_COMPLETED
        )
        for fut in lfuture:
            yield fut.result()


class Stream[T](typing.Iterable[T]):
    # copied from superstream 0.2.6 !
    # but with some improvements

    # to notify that this class is supported under annotations
    annotations.__init__

    class Collectors:
        class BaseCollector[R]:
            def __call__(self, stream: Stream[T]) -> R: ...

        class Deprecate(BaseCollector[None]):
            def __call__(self, stream):
                for i in stream:
                    ...

        @dataclasses.dataclass
        class Reducer(BaseCollector[T]):
            func: typing.Callable[[T, T], T]
            initial: T = None

            def __call__(self, iterable: typing.Iterable[T]):
                return Stream(iterable).reduce(func=self.func, initial=self.initial)

        class OneByOneCollector[R](BaseCollector[R]):
            func: typing.Callable[[typing.Self, R, T], R]
            initial: R = None
            initial_func: typing.Optional[typing.Callable[[typing.Self], R]] = None

            def __call__(self, iterable: typing.Iterable[T]) -> R:
                val = self.initial_func() if self.initial_func else self.initial
                for i in iterable:
                    val = self.func(val, i)
                return val

        class OneByOneCollectorAsync[R](OneByOneCollector[R]):
            async def __call__(
                self,
                iterable: typing.Iterable[
                    types.CoroutineType[typing.Any, typing.Any, T]
                ],
            ):
                val = self.initial or (self.initial_func and self.initial_func())
                if isinstance(iterable, types.AsyncGeneratorType):
                    async for i in iterable:
                        val = await self.func(val, i)
                else:
                    for i in iterable:
                        val = await self.func(val, i)
                return val

        @dataclasses.dataclass
        class join(BaseCollector[str]):
            separator: str = ""

            def __call__(self, stream):
                return self.separator.join(stream)

        try:
            import numpy as np

            class ndarray(BaseCollector[np.ndarray]):
                def __call__(self, stream):
                    import numpy as np

                    return np.array(list(stream))

        except ImportError:
            pass

        @dataclasses.dataclass
        class fork(BaseCollector[T]):
            n: int

            def __call__(self, stream):
                return itertools.tee(stream, self.n)

        list = list
        set = set
        set_union = lambda x: set().union(x)

        class DictUnion[K, V](OneByOneCollector[dict[K, V]]):
            initial_func = dict

            def func(self, d: dict[K, V], v: V):
                d.update(v)
                return d

        class StringIo[K, V](OneByOneCollector[io.StringIO]):
            initial_func = io.StringIO

            def func(self, buf: io.StringIO, x: str):
                buf.write(x)
                return buf

        class print(OneByOneCollector[None]):
            def __init__(self, *a, **kw):
                super().__init__()
                self.a, self.kw = a, kw

            def func(self, buf: None, x: str):
                print(x, *self.a, **self.kw)

        class sum(OneByOneCollector[T]):
            initial = 0

            def func(self, buf: T, x: T):
                return buf + x

        class product(OneByOneCollector[T]):
            initial = 1

            def func(self, buf: T, x: T):
                return buf * x

        @dataclasses.dataclass
        class toMap[K, V](BaseCollector[dict[K, V]]):
            """supports default predK and predV as taking tuple[K, V]"""

            predK: typing.Callable[[T], K] = None
            predV: typing.Callable[[T], V] = None

            def __post_init__(self):
                self.predK = self.predK or (lambda k, v: k)
                self.predV = self.predV or (lambda k, v: v)

            def __call__(self, it):
                return Stream(it).to_map(self.predK, self.predV)

    @dataclasses.dataclass
    class PredProcessOption(UnionableClass):
        enable_unpacking: bool = ParamValueUnset
        enable_awaiting: bool = ParamValueUnset
        __all_field_names__ = UnionableClass._all_field_names_of_dataclass

        @staticmethod
        def default():
            return Stream.PredProcessOption(
                enable_unpacking=True,
                enable_awaiting=True,
            )

        @staticmethod
        def unset():
            return Stream.PredProcessOption()

    def __init__(
        self,
        stream: typing.Iterable[T],
        pred_option: typing.Optional[Stream.PredProcessOption] = None,
    ):
        self._stream = iter(stream)
        self._pred_option = pred_option or self.PredProcessOption.unset()

    def enable_unpacking(self, value: bool = True) -> typing.Self:
        self._pred_option.enable_unpacking = value
        return self

    def enable_awaited(self, value: bool = True) -> typing.Self:
        self._pred_option.enable_awaiting = value
        return self

    def clone(self, stream: typing.Iterable[T] = None) -> typing.Self:
        return Stream(
            stream=stream or self._stream, pred_option=copy.copy(self._pred_option)
        )

    @typing.overload
    def _processed_pred[R](
        self: Stream[T | types.CoroutineType[typing.Any, typing.Any, T]],
        pred: typing.Callable[[T], R],
        pred_option: typing.Optional[Stream.PredProcessOption] = None,
    ) -> typing.Callable[[T], R]: ...
    @typing.overload
    def _processed_pred[*Ts, R](
        self: Stream[
            tuple[*Ts] | types.CoroutineType[typing.Any, typing.Any, tuple[*Ts]]
        ],
        pred: typing.Callable[[*Ts], R],
        pred_option: typing.Optional[Stream.PredProcessOption] = None,
    ) -> typing.Callable[[tuple[*Ts]], R]: ...
    def _processed_pred[R](
        self,
        pred,
        pred_option: typing.Optional[Stream.PredProcessOption] = None,
    ) -> typing.Callable[[T], R]:
        def _to_be_unpacked(pred, pred_option: Stream.PredProcessOption):
            if pred_option.enable_unpacking:

                def get_arg_must_specified(pred: typing.Callable):
                    return [
                        p
                        for p in inspect.signature(pred).parameters.values()
                        if p.kind
                        in [
                            inspect.Parameter.POSITIONAL_ONLY,
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        ]
                        and p.default == inspect.Parameter.empty
                    ]

                if inspect.isfunction(pred) and len(get_arg_must_specified(pred)) > 1:
                    return True
                if (
                    inspect.isclass(pred)
                    and len(get_arg_must_specified(pred.__init__)) > 2
                ):
                    return True
            return False

        def _to_be_awaited(pred, pred_option: Stream.PredProcessOption):
            return pred_option.enable_awaiting and inspect.iscoroutinefunction(pred)

        pred_option = (
            (pred_option or Stream.PredProcessOption.unset())
            | self._pred_option
            | Stream.PredProcessOption.default()
        )
        if _to_be_awaited(pred, pred_option):
            if _to_be_unpacked(pred, pred_option):
                pred_dealing_with_unpackeds = pred

                @functools.wraps(pred)
                async def pred_dealing_with_tuple_async_form[*Ts](x: tuple[*Ts]):
                    assert isinstance(
                        x, tuple
                    ), f"{x} is not a tuple that able to be unpacked."
                    return await pred_dealing_with_unpackeds(*x)

                pred = pred_dealing_with_tuple_async_form
            unawaited_pred = pred

            @functools.wraps(pred)
            async def pred_awaited(x):
                if type(x) == types.CoroutineType:
                    x = await x
                return await unawaited_pred(x)

            pred = pred_awaited
        elif _to_be_unpacked(pred, pred_option):
            pred_dealing_with_unpackeds = pred

            @functools.wraps(pred)
            def pred_dealing_with_tuple[*Ts](x: tuple[*Ts]):
                assert isinstance(
                    x, tuple
                ), f"{x} is not a tuple that able to be unpacked."
                return pred_dealing_with_unpackeds(*x)

            pred = pred_dealing_with_tuple
        return pred

    def __iter__(self):
        return self._stream

    @staticmethod
    def of(*args: T) -> Stream[T]:
        return Stream(args)

    @typing.overload
    def map[*Ts, R](
        self: Stream[tuple[*Ts]],
        func: typing.Callable[[*Ts], R],
        pred_option: Stream.PredProcessOption = None,
    ) -> Stream[R]: ...
    @typing.overload
    def map[R](
        self,
        func: typing.Callable[[T], R],
        pred_option: Stream.PredProcessOption = None,
    ) -> Stream[R]: ...
    def map[R](
        self,
        func: typing.Callable[[T], R],
        pred_option: Stream.PredProcessOption = None,
    ) -> Stream[R]:
        func = self._processed_pred(func, pred_option=pred_option)
        return self.clone(map(func, self._stream))

    @typing.overload
    def flat_map[*Ts, R](
        self: Stream[tuple[*Ts]],
        func: typing.Callable[[*Ts], typing.Iterable[R]],
        pred_option: Stream.PredProcessOption = None,
    ) -> Stream[R]: ...
    @typing.overload
    def flat_map[R](
        self,
        func: typing.Callable[[T], typing.Iterable[R]],
        pred_option: Stream.PredProcessOption = None,
    ) -> Stream[R]: ...
    def flat_map[R](
        self,
        func: typing.Callable[[T], typing.Iterable[R]],
        pred_option: Stream.PredProcessOption = None,
    ) -> Stream[R]:
        func = self._processed_pred(func, pred_option=pred_option)
        return self.clone(itertools.chain.from_iterable(map(func, self._stream)))

    @typing.overload
    def filter[*Ts](
        self: Stream[tuple[*Ts]],
        func: typing.Callable[[*Ts], bool] = None,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Self: ...
    @typing.overload
    def filter(
        self,
        func: typing.Callable[[T], bool] = None,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Self: ...
    def filter(
        self,
        func: typing.Callable[[T], bool] = None,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Self:
        func = func or IdentityMapping
        func = self._processed_pred(func, pred_option=pred_option)
        return self.clone(filter(func, self._stream))

    @typing.overload
    def for_each[*Ts](
        self: Stream[tuple[*Ts]],
        func: typing.Callable[[*Ts], None],
        pred_option: Stream.PredProcessOption = None,
    ) -> None: ...
    @typing.overload
    def for_each(
        self,
        func: typing.Callable[[T], None],
        pred_option: Stream.PredProcessOption = None,
    ) -> None: ...
    def for_each(
        self,
        func: typing.Callable[[T], None],
        pred_option: Stream.PredProcessOption = None,
    ) -> None:
        func = self._processed_pred(func, pred_option=pred_option)
        for i in self._stream:
            func(i)

    @typing.overload
    def peek[*Ts](
        self: Stream[tuple[*Ts]],
        func: typing.Callable[[*Ts], typing.Any],
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Self: ...
    @typing.overload
    def peek(
        self,
        func: typing.Callable[[T], typing.Any],
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Self: ...
    def peek(
        self,
        func: typing.Callable[[T], typing.Any],
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Self:
        func = self._processed_pred(func, pred_option=pred_option)

        def proc(_stream: Stream[T]) -> typing.Generator[T, None, None]:
            for i in _stream:
                func(i)
                yield i

        return self.clone(proc(self._stream))

    @typing.overload
    def distinct[*Ts, R](
        self: Stream[tuple[*Ts]],
        pred: typing.Callable[[*Ts], R] = lambda *x: x,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Self: ...
    @typing.overload
    def distinct[R](
        self,
        pred: typing.Callable[[T], R] = lambda x: x,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Self: ...
    def distinct[R](
        self,
        pred: typing.Callable[[T], R] = lambda x: x,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Self:
        pred = self._processed_pred(pred, pred_option=pred_option)

        def generator(_stream: Stream[T]) -> typing.Generator[T, None, None]:
            existeds = set()
            for i in _stream:
                if pred(i) not in existeds:
                    existeds.add(pred(i))
                    yield i

        return self.clone(generator(self._stream))

    @typing.overload
    def sorted[*Ts, R](
        self: Stream[tuple[*Ts]],
        func: typing.Callable[[*Ts], R] = lambda *x: x,
        reverse=False,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Self: ...
    @typing.overload
    def sorted[R](
        self,
        func: typing.Callable[[T], R] = lambda x: x,
        reverse=False,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Self: ...
    def sorted[R](
        self,
        func=None,
        reverse=False,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Self:
        if func:
            func = self._processed_pred(func, pred_option=pred_option)
        return self.clone(sorted(self._stream, key=func, reverse=reverse))

    def count(self) -> int:
        cnt = itertools.count()
        collections.deque(zip(self._stream, cnt), maxlen=0)
        return next(cnt)

    def sum(self) -> T:
        return sum(self._stream)

    @typing.overload
    def group_by[*Ts, K](
        self: Stream[tuple[*Ts]],
        func: typing.Callable[[*Ts], K],
        pred_option: Stream.PredProcessOption = None,
    ) -> dict[K, list[tuple[*Ts]]]: ...
    @typing.overload
    def group_by[K](
        self,
        func: typing.Callable[[T], K],
        pred_option: Stream.PredProcessOption = None,
    ) -> dict[K, list[T]]: ...
    def group_by[K](
        self,
        func: typing.Callable[[T], K],
        pred_option: Stream.PredProcessOption = None,
    ) -> dict[K, list[T]]:
        func = self._processed_pred(func, pred_option=pred_option)
        groups = {}
        for i in self._stream:
            groups.setdefault(func(i), []).append(i)
        return groups

    def reduce(
        self,
        func: typing.Callable[[T, T], T],
        initial: T = None,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Optional[T]:
        func = (
            self.clone()
            .enable_unpacking(False)
            ._processed_pred(func, pred_option=pred_option)
        )
        if initial is not None:
            return functools.reduce(func, self._stream, initial)
        else:
            try:
                return functools.reduce(func, self._stream)
            except TypeError:
                return None

    def limit(self, max_size: int) -> typing.Self:
        return self.clone(itertools.islice(self._stream, max_size))

    def skip(self, n: int) -> typing.Self:
        return self.clone(itertools.islice(self._stream, n, None))

    def catch_exception[R](
        self,
        exception_class_or_tuple: type[BaseException] | tuple[type[BaseException]],
        func: typing.Callable[[T, BaseException], R],
    ) -> Stream[T | R]:
        def deal_ecxception(stream):
            while True:
                try:
                    r = next(stream)
                except BaseException as e:
                    if isinstance(e, exception_class_or_tuple):
                        r = func(e)
                    else:
                        # StopIteration raises here if not captured
                        raise
                yield r

        return self.wrap_iterator(deal_ecxception)

    @typing.overload
    def min[*Ts, V](
        self: Stream[tuple[*Ts]],
        func: typing.Callable[[*Ts], V] = lambda *x: x,
        default: T = None,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Optional[tuple[*Ts]]: ...
    @typing.overload
    def min[V](
        self,
        func: typing.Callable[[T], V] = lambda x: x,
        default: T = None,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Optional[T]: ...
    def min[V](
        self,
        func: typing.Callable[[T], V] = lambda x: x,
        default: T = None,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Optional[T]:
        """
        :param default: use default value when stream is empty
        :param key: at lease supported __lt__ method
        """
        func = self._processed_pred(func, pred_option=pred_option)
        return min(self._stream, key=func, default=default)

    @typing.overload
    def max[*Ts](
        self: Stream[tuple[*Ts]],
        func: typing.Callable[[*Ts], typing.Any] = lambda *x: x,
        default: T = None,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Optional[tuple[*Ts]]: ...
    @typing.overload
    def max(
        self,
        func: typing.Callable[[T], typing.Any] = lambda x: x,
        default: T = None,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Optional[T]: ...
    def max(
        self,
        func: typing.Callable[[T], typing.Any] = lambda x: x,
        default: T = None,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Optional[T]:
        """
        :param default: use default value when stream is empty
        :param key: at lease supported __lt__ method
        """
        func = self._processed_pred(func, pred_option=pred_option)
        return max(self._stream, key=func, default=default)

    @typing.overload
    def minmax[*Ts](
        self: Stream[tuple[*Ts]],
        func: typing.Callable[[*Ts], typing.Any] = lambda *x: x,
        default: T = None,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Optional[tuple[*Ts]]: ...
    @typing.overload
    def minmax(
        self,
        func: typing.Callable[[T], typing.Any] = lambda x: x,
        default: T = None,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Optional[T]: ...
    def minmax(
        self,
        func: typing.Callable[[T], typing.Any] = lambda x: x,
        default: T = None,
        pred_option: Stream.PredProcessOption = None,
    ) -> typing.Optional[T]:
        """
        :param default: use default value when stream is empty
        :param key: at lease supported __lt__ method
        """
        func = self._processed_pred(func, pred_option=pred_option)
        mini = maxi = None
        for i in self._stream:
            keyi = func(i)
            if mini is None or keyi < mini:
                mini = keyi
            if maxi is None or keyi > maxi:
                maxi = keyi
        return mini, maxi

    def find_first(self) -> typing.Optional[T]:
        try:
            return next(self._stream)
        except StopIteration:
            return None

    @typing.overload
    def any_match[*Ts](
        self: Stream[tuple[*Ts]],
        func: typing.Callable[[*Ts], bool],
        pred_option: Stream.PredProcessOption = None,
    ) -> bool: ...
    @typing.overload
    def any_match(
        self,
        func: typing.Callable[[T], bool],
        pred_option: Stream.PredProcessOption = None,
    ) -> bool: ...
    def any_match(
        self,
        func: typing.Callable[[T], bool],
        pred_option: Stream.PredProcessOption = None,
    ) -> bool:
        """
        this is equivalent to
            for i in self._stream:
                if func(i):
                    return True
            return False
        :param func:
        :return:
        """
        func = self._processed_pred(func, pred_option=pred_option)
        return any(map(func, self._stream))

    @typing.overload
    def all_match[*Ts](
        self: Stream[tuple[*Ts]],
        func: typing.Callable[[*Ts], bool],
        pred_option: Stream.PredProcessOption = None,
    ) -> bool: ...
    @typing.overload
    def all_match(
        self,
        func: typing.Callable[[T], bool],
        pred_option: Stream.PredProcessOption = None,
    ) -> bool: ...
    def all_match(
        self,
        func: typing.Callable[[T], bool],
        pred_option: Stream.PredProcessOption = None,
    ) -> bool:
        func = self._processed_pred(func, pred_option=pred_option)
        return all(map(func, self._stream))

    @typing.overload
    def none_match[*Ts](
        self: Stream[tuple[*Ts]],
        func: typing.Callable[[*Ts], bool],
        pred_option: Stream.PredProcessOption = None,
    ) -> bool: ...
    @typing.overload
    def none_match(
        self,
        func: typing.Callable[[T], bool],
        pred_option: Stream.PredProcessOption = None,
    ) -> bool: ...
    def none_match(
        self,
        func: typing.Callable[[T], bool],
        pred_option: Stream.PredProcessOption = None,
    ) -> bool:
        func = self._processed_pred(func, pred_option=pred_option)
        return not self.any_match(func)

    def to_list(self) -> list[T]:
        return list(self._stream)

    def to_set(self) -> set[T]:
        return set(self._stream)

    @typing.overload
    def to_dict[*Ts, K, V](
        self: Stream[tuple[*Ts]],
        k: typing.Callable[[*Ts], K],
        v: typing.Callable[[*Ts], V],
        pred_option_k: Stream.PredProcessOption = None,
        pred_option_v: Stream.PredProcessOption = None,
    ) -> dict[K, V]: ...
    @typing.overload
    def to_dict[K, V](
        self,
        k: typing.Callable[[T], K],
        v: typing.Callable[[T], V],
        pred_option_k: Stream.PredProcessOption = None,
        pred_option_v: Stream.PredProcessOption = None,
    ) -> dict[K, V]: ...
    def to_dict[K, V](
        self,
        k: typing.Callable[[T], K],
        v: typing.Callable[[T], V],
        pred_option_k: Stream.PredProcessOption = None,
        pred_option_v: Stream.PredProcessOption = None,
    ) -> dict[K, V]:
        k = self._processed_pred(k, pred_option=pred_option_k)
        v = self._processed_pred(v, pred_option=pred_option_v)
        return {k(i): v(i) for i in self._stream}

    to_map = to_dict

    @typing.overload
    def collect[R](self, collector: Stream.Collectors.BaseCollector[R]) -> R: ...
    @typing.overload
    def collect[R](self, func: typing.Callable[[typing.Iterable[T]], R]) -> R: ...
    def collect[R](self, func: typing.Callable[[typing.Iterable[T]], R]) -> R:
        """
        difference with reduce is that,
        this is used on an iterable,
        reduce is used on two of items
        """
        return func(self._stream)

    def gather_async[R_Futr](
        self: Stream[types.CoroutineType[typing.Any, typing.Any, R_Futr]],
        concurrency: int = None,
    ) -> Stream[R_Futr]:
        """
        use like:
            async def task(x):
                await asyncio.sleep(1)
                return x
            Stream(range(10)).map(task).gather_async(limit).count()
        keeps order as asyncio.gather did
        """

        async def gen2agen(_stream):
            for i in _stream:
                yield i

        async def agen2list(agen):
            r = []
            async for i in agen:
                r.append(i)
            return r

        async def main(_stream):
            agen = gen2agen(_stream)
            gathered_agen = GatherAsyncFutureGenerator(agen, concurrency=concurrency)
            r = await agen2list(gathered_agen)
            return r

        def run(_stream):
            yield from asyncio.run(main(_stream))

        return self.wrap_iterator(run)

    def gather_thread_future[R_Futr](
        self: Stream[concurrent.futures.Future[R_Futr]],
        keep_in_order: bool = True,
    ) -> Stream[R_Futr]:
        """
        use like:
            def costly_function():
                v = 0
                for i in range(50000000):
                    v += 1
                return v
            pool = concurrent.futures.ThreadPoolExecutor()
            r = (
                Stream(range(10))
                .map(lambda x: pool.submit(costly_function))
                .gather_thread_future()
                .collect(list)
            )
        goes faster if not keep order maybe
        """
        order_considered = (
            self.wrap_iterator(concurrent.futures.as_completed)
            if not keep_in_order
            else self
        )
        return order_considered.map(lambda x: x.result())

    def wrap_iterator[R](
        self, iterator: typing.Callable[[typing.Iterable[T]], typing.Iterable[R]]
    ) -> Stream[R]:
        return self.clone(iterator(self._stream))

    def reversed(self) -> typing.Self:
        # not lazy, maybe costly
        return self.clone(reversed(list(self._stream)))


@Singleton
class GSLogger:
    loggingFormat = "%(asctime)s - %(levelname)s - %(message)s"
    bulletinLogFormat = "%(message)s"
    loggingLevel = logging.INFO

    DefaultGlobalSysLoggerName = "GLOBAL_SYS_LOGGER"

    def _InnerLoggerShorthand(name):
        def shortHand(self, msg, *a, **kw):
            getattr(self.logger, name)(msg, *a, **kw)

        return shortHand

    debug = _InnerLoggerShorthand("debug")
    info = _InnerLoggerShorthand("info")
    warning = _InnerLoggerShorthand("warning")
    error = _InnerLoggerShorthand("error")
    critical = _InnerLoggerShorthand("critical")

    class Handlers:
        @staticmethod
        def ConsoleHandler():
            return logging.StreamHandler()

        FileHandlerDefaultPath = "asset/log/"

        @staticmethod
        def FileHandler(fileName=None, logFilePath=None):
            fileName = fileName or f"{datetime.datetime.now().strftime('%Y-%m-%d')}.log"
            logFilePath = logFilePath or GSLogger.Handlers.FileHandlerDefaultPath
            EnsureDirectoryExists(logFilePath)
            return logging.FileHandler(os.path.join(logFilePath, fileName))

    def __init__(self, handlers: list[logging.Handler] = None):
        # Create a logger
        if handlers is None:
            handlers = [self.Handlers.ConsoleHandler(), self.Handlers.FileHandler()]
        handlers = NormalizeIterableOrSingleArgToIterable(handlers)
        logger = logging.getLogger(self.DefaultGlobalSysLoggerName)
        logger.setLevel(self.loggingLevel)
        for h in handlers:
            h.setFormatter(logging.Formatter(self.loggingFormat))
            logger.addHandler(h)

        self.logger = logger

    @EasyWrapper
    @staticmethod
    def ExceptionLogged(f, execType=Exception):
        execType = tuple(NormalizeIterableOrSingleArgToIterable(execType))

        @functools.wraps(f)
        def f2(*args, **kwargs):
            try:
                return f(*args, **kwargs)
            except BaseException as err:
                if isinstance(err, execType):
                    GSLogger().error(err)
                raise err

        return f2

    @EasyWrapper
    @staticmethod
    def TimeLogged(f):

        @functools.wraps(f)
        def f2(*args, **kwargs):
            stt = SingleSectionedTimer(True)
            ret = f(*args, **kwargs)
            GSLogger().info(f"time cost of {f.__name__}: {stt.get()}")
            return ret

        return f2


def SuccessOrDefault[R](
    f: typing.Callable[[], R],
    default=None,
    execType: type[Exception] | tuple[type[Exception]] = Exception,
) -> typing.Optional[R]:
    try:
        return f()
    except Exception as e:
        if isinstance(e, execType):
            return default
        else:
            raise


class CommitUnpressureizer:
    def __init__(self, func: typing.Callable, interval=None, commit_on_close=True):
        self.func = func
        self.interval = interval
        self.commit_on_close = commit_on_close
        self.count = 0
        self.lock = threading.Lock()

    def __del__(self):
        if self.commit_on_close and self.count != 0:
            self.force_commit()

    def commit(self):
        commit = None
        with self.lock:
            if self.interval is None or self.count >= self.interval:
                self.count = 0
                commit = True
            else:
                commit = False
            self.count += 1
        if commit:
            self.func()

    def force_commit(self):
        self.func()


class SingletonIsolation:
    @classmethod
    def get_instance(cls) -> typing.Any: ...


class SingletonContextIsolation(SingletonIsolation):
    _inst_dict: contextvars.ContextVar[
        dict[type[SingletonIsolation], SingletonIsolation]
    ] = contextvars.ContextVar("_inst_dict")

    @classmethod
    def get_instance(cls):
        store = cls.get_or_init_inst_dict()
        return ComputeIfAbsent(store, cls.__qualname__, cls)

    @classmethod
    def get_or_init_inst_dict(cls):
        try:
            store = cls._inst_dict.get()
        except LookupError:
            store = {}
            cls._inst_dict.set(store)
        return store


class SingletonGlobalIsolation(SingletonIsolation):
    _inst_dict = dict()

    @classmethod
    def get_instance(cls):
        return ComputeIfAbsent(cls._inst_dict, cls.__qualname__, cls)


def ccomma[*Ts, T](*a: typing.Unpack[tuple[*Ts, T]]) -> T:
    return a[-1]


def GetAllSubclass[T](cls: type[T]) -> dict[str, type[T]]:
    """递归获取所有子类的信息"""
    result = {}
    # 添加子类类名:子类的映射
    result[cls.__name__] = cls
    for subclass in cls.__subclasses__():
        # 递归处理下一级子类
        result.update(GetAllSubclass(subclass))

    return result
